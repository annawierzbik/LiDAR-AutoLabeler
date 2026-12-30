# Skrypty archiwalne

Nie są potrzebne w obecnej instalacji; zostają dla danych z wcześniejszych etapów projektu.

- `import_sessions.py` jednorazowo przenosił sesje zapisane w plikach JSON (`results/sessions/*.json`, format v1 i v2) do bazy PostgreSQL, gdy magazyn sesji przeszedł z plików na bazę (ADR 0010).
- `assign_session_owner.py` przypisywał sesje zaimportowane bez właściciela (sprzed kont użytkowników) do wskazanego użytkownika, z nowym kluczem sesji (ADR 0017).

Uruchomienie: `python -m scripts.legacy.import_sessions ...`, `python -m scripts.legacy.assign_session_owner ...`.
