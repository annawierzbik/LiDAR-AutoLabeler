"""Sequences: zip upload (any user) and folder registration below LAL_DATA_ROOT (admins), docs/adr/0018."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from api.deps import AdminUser, CurrentUser, Page, Svc, owner_filter
from api.errors import ApiError, not_found, responses
from infra.sequence_store import (
    InUse,
    TooLarge,
    UploadRejected,
    delete_upload_files,
    extract_frames,
    new_upload_prefix,
    remove_upload,
    resolve_registered,
)

router = APIRouter(prefix="/api/v1", tags=["sequences"])


class Register(BaseModel):
    path: str = Field(description="folder below LAL_DATA_ROOT: relative to it, or absolute")
    name: str | None = Field(None, max_length=200)
    owner_id: int | None = Field(None, description="user the sequence belongs to (default: the admin)")


class SequenceView(BaseModel):
    id: int
    name: str
    source: str
    num_frames: int
    owner_id: int | None
    created_at: str


def _validate(folder: Path) -> int:
    from ingestion.folder import validate_folder

    try:
        return validate_folder(folder)
    except (OSError, ValueError) as exc:
        raise ApiError(400, str(exc)) from None


@router.get("/sequences", responses=responses())
def list_sequences(page: Page, user: CurrentUser,
                   svc: Svc):
    """The user's sequences (admins: everyone's), newest first."""
    return page.wrap(*svc.sequences.page(owner_filter(user), page.limit, page.offset))


@router.get("/sequences/{seq_id}", response_model=SequenceView, responses=responses(404))
def get_sequence(seq_id: int, user: CurrentUser, svc: Svc):
    try:
        seq = svc.sequences.get(seq_id, owner_filter(user))
    except KeyError:
        raise not_found("sequence", seq_id) from None
    seq.pop("spec")
    return seq


@router.post("/sequences/upload", status_code=201, response_model=SequenceView, responses=responses(400, 403, 413),
             openapi_extra={"requestBody": {"required": True, "content": {"application/zip": {
                 "schema": {"type": "string", "format": "binary"}}}}})
async def upload_sequence(request: Request, name: Annotated[str, Query(min_length=1, max_length=200)],
                          user: CurrentUser, svc: Svc):
    """Upload a zip of .bin frames (the request body, Content-Type application/zip). Limits:
    LAL_UPLOAD_MAX_BYTES for the archive, LAL_UPLOAD_MAX_UNPACKED_BYTES unpacked. The frames must
    be in one folder of the archive; names are checked (no paths outside it, no links). The frames
    go to the uploads blob area under seq-<random>/ (docs/adr/0020); the archive itself is only a
    temporary file of this process."""
    from infra.sequences import validate_upload
    from infra.storage import uploads_store

    s = svc.settings
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > s.upload_max_bytes:
        raise ApiError(413, f"the archive is larger than {s.upload_max_bytes} bytes")
    fd, tmp = tempfile.mkstemp(prefix="lal-upload-", suffix=".zip")
    prefix = new_upload_prefix()
    blobs = uploads_store()
    try:
        size = 0
        with os.fdopen(fd, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > s.upload_max_bytes:
                    raise ApiError(413, f"the archive is larger than {s.upload_max_bytes} bytes")
                f.write(chunk)
        try:
            await run_in_threadpool(extract_frames, Path(tmp), blobs, prefix, s.upload_max_unpacked_bytes)
        except TooLarge as exc:
            raise ApiError(413, str(exc)) from None
        except UploadRejected as exc:
            raise ApiError(400, str(exc)) from None
        try:
            frames = await run_in_threadpool(validate_upload, blobs, prefix)
        except (OSError, ValueError) as exc:
            await run_in_threadpool(remove_upload, blobs, prefix)
            raise ApiError(400, str(exc)) from None
    finally:
        Path(tmp).unlink(missing_ok=True)
    from infra.sequences import upload_frame_keys

    names = [k[len(prefix) + 1:] for k in await run_in_threadpool(upload_frame_keys, blobs, prefix)]   # listed once
    return await run_in_threadpool(svc.sequences.add, name.strip(), "upload", prefix,
                                   {"blob_prefix": prefix, "frames": names}, frames, user.id)


@router.post("/sequences/register", status_code=201, response_model=SequenceView, responses=responses(400, 403, 404))
def register_sequence(body: Register, admin: AdminUser, svc: Svc):
    """Register a folder of .bin frames below LAL_DATA_ROOT (admins only). Paths outside the root,
    also through symbolic links, are refused."""
    try:
        folder = resolve_registered(body.path, svc.settings.data_root)
    except PermissionError as exc:
        raise ApiError(403, str(exc), code="outside_data_root") from None
    frames = _validate(folder)
    owner = body.owner_id if body.owner_id is not None else admin.id
    if svc.users.get(owner) is None:
        raise not_found("user", owner)
    from ingestion.folder import frame_files

    names = [p.name for p in frame_files(folder)]                     # listed once, at registration
    return svc.sequences.add(body.name or folder.name, "folder", str(folder), {"folder": str(folder), "frames": names},
                             frames, owner)


class Deleted(BaseModel):
    id: int
    sessions_deleted: list[str]
    frames_deleted: int
    cache_deleted: list[str]


@router.delete("/sequences/{seq_id}", response_model=Deleted, responses=responses(403, 404, 409))
def delete_sequence(seq_id: int, user: CurrentUser, svc: Svc,
                    force: Annotated[bool, Query(description="admins only: also delete its sessions")] = False):
    """Delete an uploaded sequence (its owner or an admin): the row, its tabs, the uploaded frames and
    its detection-cache entries. Refused (409 `in_use`) while it has sessions, unless an admin sends
    `force=true` (the sessions are deleted too), and while an opening of it is queued or running.
    Registered folders are not uploads (409 `not_an_upload`): their files belong to the data root."""
    from infra.storage import uploads_store
    from pipeline.session_builder import results_blobs

    try:
        seq = svc.sequences.get(seq_id, owner_filter(user))
    except KeyError:
        raise not_found("sequence", seq_id) from None
    if seq["source"] != "upload":
        raise ApiError(409, "only uploaded sequences can be deleted; a registered folder stays in the data root",
                       code="not_an_upload")
    if force and not user.is_admin:
        raise ApiError(403, "only an admin can delete a sequence that still has sessions", code="forbidden")
    try:
        gone = svc.sequences.delete(seq_id, force)
    except KeyError:
        raise not_found("sequence", seq_id) from None
    except InUse as exc:
        what = ("sessions exist for this sequence (an admin can delete them with force=true)"
                if exc.reason == "sessions" else "the sequence is being opened; cancel or wait for the job")
        raise ApiError(409, what, code="in_use", details={exc.reason: exc.items}) from None
    files = delete_upload_files(gone, uploads_store(), results_blobs())
    return {"id": seq_id, "sessions_deleted": gone["sessions"], **files}
