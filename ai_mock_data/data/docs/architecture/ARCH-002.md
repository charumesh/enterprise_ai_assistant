---
doc_id: ARCH-002
title: "Card processing architecture"
department: cards
document_type: architecture
access_level: confidential
created_date: 2026-09-10
---

# Card processing architecture

## Components
Two services handle cards.

**Card Authorization Service** decides in real time whether a card transaction is approved. It receives requests from card terminals, cash machines and online merchants.

**Card Management Service** holds card records and settings: status, spending limits and online payment controls. It serves the card controls screen in the mobile app and the staff card tool.

## Dependencies
Card Authorization Service depends on:
- Payments Database Cluster for authorisation records;
- Fraud Screening Engine for a mandatory risk decision;
- Core Ledger Database for balances.

Card Management Service depends on Core Ledger Database and Notification Service.

## Separation of reads
Card Authorization Service keeps its own read copy of card status and limits, updated by events from Card Management Service, usually within a few seconds. It does not call Card Management Service during a purchase, so a problem with the card controls screen does not stop purchases.

## Authorisation path
1. Validate the message and card status from the read copy.
2. Apply card limits.
3. Request a risk decision over a mutually authenticated TLS connection to Fraud Screening Engine.
4. For online purchases that require it, request a cardholder challenge from Nimbrel Verify.
5. Check available balance.
6. Record and return the decision.

If the risk decision cannot be obtained, the transaction is declined with CAS-4107.

## Cardholder verification
Nimbrel Verify is an outside supplier. Calls have a time limit of 8 seconds. A circuit breaker stops calls for 60 seconds after repeated timeouts, and customers see a message saying that no payment was taken. No low-value exemption is currently approved.

## Stand-in
When Core Ledger Database cannot be reached, stand-in mode may approve transactions within tighter limits. See RB-005.

## Connections
Live authorisation and batch work use separate connection sets on Payments Database Cluster, each with its own hard limit.

## Error codes
CAS-4107 risk check unavailable; CAS-4200 stand-in limit reached; CAS-4300 balance copy too old.

## Ownership
Card Authorization Service: Marcus Dellow. Card Management Service: Yara Fennimore.
