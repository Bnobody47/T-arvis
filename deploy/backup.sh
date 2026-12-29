#!/bin/sh
# backup.sh once | backup.sh loop
# Writes one folder per backup with the database and the original files, and removes old ones.
set -eu
umask 077

run() {
	name=$(date -u +%Y%m%d-%H%M%S)
	tmp="/backups/.$name.partial"
	mkdir -p "$tmp"
	# Database first: a file uploaded in between is then only an unused extra, never a missing one.
	pg_dump --format=custom --file="$tmp/database.dump"
	pg_restore --list "$tmp/database.dump" >/dev/null
	tar -C /data -czf "$tmp/originals.tar.gz" originals
	mv "$tmp" "/backups/$name"
	echo "backup $name finished"
	find /backups -mindepth 1 -maxdepth 1 -type d -name '20*' -mtime "+${BACKUP_KEEP_DAYS:-14}" -exec rm -rf {} +
}

case "${1:-loop}" in
once) run ;;
loop)
	while true; do
		if run; then sleep "${BACKUP_INTERVAL_SECONDS:-86400}"; else
			echo "backup FAILED, trying again in 10 minutes" >&2
			rm -rf /backups/.*.partial
			sleep 600
		fi
	done
	;;
esac
