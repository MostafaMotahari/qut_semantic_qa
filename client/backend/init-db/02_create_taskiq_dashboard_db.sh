#!/bin/bash
# Creates the taskiq_dashboard database if it does not already exist.
# Runs automatically when the Postgres container first initialises.
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
  SELECT 'CREATE DATABASE taskiq_dashboard'
  WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'taskiq_dashboard')\gexec
EOSQL
