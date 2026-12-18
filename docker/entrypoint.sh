#!/bin/sh
set -eu

if [ -n "${LRE_API_AUTH_TOKEN_FILE:-}" ]; then
    if [ ! -r "$LRE_API_AUTH_TOKEN_FILE" ]; then
        printf '%s\n' "LRE_API_AUTH_TOKEN_FILE is not readable" >&2
        exit 1
    fi
    LRE_API_AUTH_TOKEN="$(cat "$LRE_API_AUTH_TOKEN_FILE")"
    export LRE_API_AUTH_TOKEN
fi

exec "$@"
