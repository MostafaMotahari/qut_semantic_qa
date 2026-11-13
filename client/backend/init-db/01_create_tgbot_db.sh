#!/bin/bash
# Creates the tgbot database if it does not already exist.
# Runs automatically when the Postgres container first initialises.
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
  SELECT 'CREATE DATABASE tgbot'
  WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'tgbot')\gexec
EOSQL
