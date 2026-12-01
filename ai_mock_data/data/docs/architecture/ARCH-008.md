---
doc_id: ARCH-008
title: "Key custody and signing architecture"
department: security
document_type: architecture
access_level: restricted
created_date: 2026-07-27
---

# Key custody and signing architecture

## Classification
Restricted. This document describes how Zentara protects its most sensitive key material. It contains no keys or secrets.

## Components
**Cairnvault** stores certificates, secrets and their records. **The key custody module** is a separate hardened device cluster that generates and uses root and signing keys without releasing them.

## Key hierarchy
1. An offline root key, held on custody devices that are powered on only for ceremonies.
2. Two issuing authorities signed by the root: one for service certificates and one for staff and device certificates.
3. Operational keys issued under these authorities.

Issuing authority certificates are rotated well before expiry. When a new intermediate is published, every chain bundle that includes the old one must be rebuilt from Cairnvault.

## Separation of duties
No single person can use the root key. A ceremony needs three of five key holders, an independent witness and a written script approved in advance. Administrators of Cairnvault cannot also approve their own access requests.

## Access paths
Normal access uses individual identities with multi-factor sign-in and time-limited elevation. Services use their own identities with the narrowest possible scope. Emergency access is covered by a separate restricted runbook and requires two custodians.

## Signing services
Services request signatures from the custody module and never receive the private key. Each key has an allow list of calling services and a rate limit. Requests outside either are refused and alerted.

## Logging
Every use of a key and every change to a record is written to an append-only log held on separate infrastructure. Security reviews a sample weekly and all root ceremony records.

## Recovery
Encrypted backups of key material are split between two sites. Restoring them needs the same number of key holders as a root ceremony. A recovery exercise takes place once a year with test keys.

## Known improvement areas
Some older records still need their endpoint lists checked. Until that is finished, an expiry report may understate where a certificate is installed. The Identity and Access team tracks this work monthly.

## Ownership
Chief Information Security Officer, with Farid Lomax as technical owner.
