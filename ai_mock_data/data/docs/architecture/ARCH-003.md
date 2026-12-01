---
doc_id: ARCH-003
title: "Transfer Engine architecture"
department: payments
document_type: architecture
access_level: internal
created_date: 2026-11-23
---

# Transfer Engine architecture

## Role
Transfer Engine processes transfers between Zentara accounts and outbound interbank transfers. Inbound interbank credits are posted through the same ledger interface.

## Dependencies
- **Payments Database Cluster** stores each instruction and its state.
- **Core Ledger Database** records debits and credits.
- **Fraud Screening Engine** assesses transfers above risk thresholds.
- **Quorvane**, an outside clearing provider, carries outbound interbank instructions.

## Instruction states
received, validated, posted, sent, acknowledged, completed, held, returned. A transfer shown to the customer as pending is in any state before completed.

## Idempotency
Every instruction carries a unique reference from the channel. Repeated submissions with the same reference are not processed twice. Replays after an interruption use the same reference.

## Clearing connection
Outbound workers keep long-lived mutually authenticated sessions to Quorvane and recycle them shortly after 02:00 UTC. Because existing sessions can outlive a credential problem, monitoring opens a fresh test session every five minutes and does not rely on traffic flowing over old ones.

## Holding queue
When clearing is unavailable, an operator can enable the holding queue. Instructions are stored and not sent. They can be held for up to 24 hours. Release is rate limited. See the clearing runbook, held by Payments Engineering.

## Limits
Per-transfer and daily limits are held in a configuration file released through cfgctl and reloaded without restart. Amount fields include the unit in their names, and values are validated against the previous release.

## Database connections
Each instance has a fixed pool. Every code path that borrows a connection must return it, including retry and error paths. Per-instance use is monitored with an alert at 80 percent.

## Error codes
| Code | Meaning |
|---|---|
| TRF-2209 | Outbound clearing session could not be established; the handshake or network reason is logged alongside |
| TRF-1180 | No database connection available |
| TRF-3014 | Transfer exceeds a configured limit |

## Maintenance
Work that stops transfers needs an approved window and seven days of customer notice. Scheduled transfers falling due in the window are moved beforehand.

## Ownership
Service owner: Sofia Brannick.
