#!/bin/bash
# Creates the llm_proxy database if it does not already exist.
# Runs automatically when the Postgres container first initialises.
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
  SELECT 'CREATE DATABASE llm_proxy'
  WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'llm_proxy')\gexec
EOSQL
