#!/bin/sh
# restore.sh BACKUP_NAME - replaces the database and adds back the original files.
# The backup goes into a new database first, so a failed restore leaves the current one untouched.
set -eu
dir="/backups/${1:?Give a backup name, for example 20270101-030000}"
[ -f "$dir/database.dump" ] || { echo "No backup found in $dir" >&2; exit 1; }
new="${PGDATABASE}_restore"
dropdb --if-exists "$new"
createdb "$new"
pg_restore --no-owner --exit-on-error --dbname="$new" "$dir/database.dump"
# Keep the owner: the app runs as its own user and must be able to add and remove files.
tar -C /data -xzf "$dir/originals.tar.gz" --same-owner --numeric-owner
dropdb --if-exists --force "$PGDATABASE"
psql -q -d postgres -c "ALTER DATABASE \"$new\" RENAME TO \"$PGDATABASE\""
echo "restored $1"
