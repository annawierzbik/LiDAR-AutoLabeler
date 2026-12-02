#!/bin/sh
# Runs before the nginx image's own entrypoint (docker-compose.yml): writes the access rules of the
# ops hosts (db., s3., metrics., swagger.localhost; docs/adr/0027) into /etc/nginx/ops/gate.conf.
#
#   LAL_OPS_PASSWORD unset (the normal stack): every ops host answers 404.
#   LAL_OPS_PASSWORD set (docker-compose.ops.yml): basic auth for LAL_OPS_USER (default "ops") with a
#     SHA-512 crypt hash made here (htpasswd only in the container, never in the repository), and
#     only the source addresses of LAL_OPS_ALLOW (IPs / CIDRs, separated by spaces or commas;
#     default: 127.0.0.1 and the Docker host, i.e. the gateway of this container's network).
set -eu

dir=/etc/nginx/ops
mkdir -p "$dir"

if [ -z "${LAL_OPS_PASSWORD:-}" ]; then
    printf 'return 404;\n' > "$dir/gate.conf"
    echo "ops-gate: ops hosts off (LAL_OPS_PASSWORD is not set)"
else
    user="${LAL_OPS_USER:-ops}"
    case "$user" in *:*|"") echo "ops-gate: LAL_OPS_USER must be a non-empty name without ':'" >&2; exit 1 ;; esac
    hash=$(printf '%s' "$LAL_OPS_PASSWORD" | mkpasswd -m sha512 -P 0)    # the password never on a command line
    printf '%s:%s\n' "$user" "$hash" > "$dir/htpasswd"
    chown root:nginx "$dir/htpasswd"
    chmod 640 "$dir/htpasswd"

    allow="${LAL_OPS_ALLOW:-}"
    if [ -z "$allow" ]; then
        gateway=$(ip route | awk '/^default/ { print $3; exit }')
        allow="127.0.0.1 ${gateway}"
    fi
    {
        printf 'satisfy all;\n'
        for a in $(printf '%s' "$allow" | tr ',' ' '); do
            if ! printf '%s' "$a" | grep -Eq '^[0-9A-Fa-f.:]+(/[0-9]{1,3})?$'; then
                echo "ops-gate: '$a' in LAL_OPS_ALLOW is not an IP address or CIDR" >&2
                exit 1
            fi
            printf 'allow %s;\n' "$a"
        done
        printf 'deny all;\n'
        printf 'auth_basic "LiDAR AutoLabeler operations";\n'
        printf 'auth_basic_user_file %s/htpasswd;\n' "$dir"
    } > "$dir/gate.conf"
    echo "ops-gate: ops hosts on for user ${user}, allowed sources: ${allow}"
fi

exec /docker-entrypoint.sh "$@"
