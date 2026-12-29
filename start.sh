#!/bin/sh
# Starts T-arvis with Docker. Creates .env with random passwords the first time.
set -eu
cd "$(dirname "$0")"
secret() { od -An -N18 -tx1 /dev/urandom | tr -d ' \n'; }
if [ ! -f .env ]; then
	(umask 077 && sed -e "s/^POSTGRES_PASSWORD=$/POSTGRES_PASSWORD=$(secret)/" \
		-e "s/^ADMIN_PASSWORD=$/ADMIN_PASSWORD=$(secret)/" .env.example >.env)
	echo "Created .env. Your first sign-in name and password are in it (ADMIN_USERNAME, ADMIN_PASSWORD)."
fi
docker compose up -d --build --wait
echo "T-arvis is ready: http://localhost:$(sed -n 's/^HTTP_PORT=//p' .env)"
