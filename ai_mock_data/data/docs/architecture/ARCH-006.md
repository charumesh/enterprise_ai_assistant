---
doc_id: ARCH-006
title: "Database platform architecture"
department: infrastructure
document_type: architecture
access_level: internal
created_date: 2026-10-15
---

# Database platform architecture

## Clusters
Zentara runs two main shared data platforms.

**Payments Database Cluster** holds payment, transfer and card authorisation records. It is used by Payment Gateway, Transfer Engine, Card Authorization Service and Fraud Screening Engine.

**Core Ledger Database** is the system of record for balances and postings. It is used by Card Authorization Service, Card Management Service, Transfer Engine and Statement Service.

## Availability
Each platform has a primary and two replicas across two zones. Failover is automatic and normally completes in under 60 seconds. Applications must reconnect to the new primary and treat errors during failover as safe to retry only when the operation carries an idempotency key.

## Reporting replicas
Reports run only against replicas set aside for reporting. Customer-facing requests never read from them. Maintenance that can delay replication is scheduled outside reporting hours.

## Connection limits
Each platform has a ceiling on total sessions. Limits are set at three layers: per application instance, per client name and per cluster. Batch jobs use their own client names with hard limits, separate from live traffic.

Applications must:
- borrow a connection for the shortest possible time;
- never hold one while waiting for another service;
- return it on every code path;
- set a wait limit and record an error code when it is reached.

## Monitoring
For each client the dashboard shows sessions in use, idle sessions older than 60 seconds, wait time and the distance to each limit. The PDB-POOL-WAIT alert is described in RB-003.

## Schema changes
Changes are reviewed for tables, columns, indexes and constraints. Performance is tested on a full-size copy when a change touches a large table. Duration estimates from small copies are not accepted.

## Backups
Full backups run nightly and logs are shipped continuously. Restore is tested monthly into an isolated environment. The recovery point target is 5 minutes and the recovery time target is 2 hours.

## Access
Applications use individual service identities. People have no standing write access to production; temporary access is approved and recorded.

## Ownership
Database Administrator Lead: Samuel Kettering.
