---
doc_id: ARCH-001
title: "Payment Gateway architecture"
department: payments
document_type: architecture
access_level: internal
created_date: 2026-11-20
---

# Payment Gateway architecture

## Role
Payment Gateway accepts payment requests from merchants and from Mobile Banking API, validates them, routes them for processing and returns the result. It also provides the bill payment connector, the saved-card tokenisation endpoint and daily merchant settlement statement files.

## Topology
Twelve stateless nodes run across two availability zones. External traffic arrives through Edge Proxy. The hop from Edge Proxy to Payment Gateway uses mutual TLS: each side presents a certificate and checks the other's.

## Dependencies
- **Edge Proxy** for inbound traffic.
- **Authentication Service** to check merchant and app credentials.
- **Fraud Screening Engine** for a risk decision on each payment.
- **Payments Database Cluster** to store payment records and idempotency keys.

## Request flow
1. Edge Proxy forwards the request.
2. The gateway authenticates the caller and checks the idempotency key.
3. The routing table maps the merchant category to a named route.
4. A pending payment record is written and committed.
5. The risk decision is requested.
6. The result is written and returned.

Steps 4 and 6 use separate short database transactions so that no database connection is held while another service is being called.

## Routing configuration
The routing table is released through cfgctl, separately from application code. Every category must point to a route defined in the same release; validation rejects the file otherwise.

## Database connections
Each node has its own pool of connections to Payments Database Cluster. Wait time and connections in use are shown per node. Reporting queries use a read replica with a separate pool.

## Error codes
| Code | Meaning |
|---|---|
| PGW-5031 | The gateway cannot be reached from the front layer |
| PGW-4220 | No usable route for this request |
| PDB-POOL-TIMEOUT | No database connection available within the wait limit |
| PGW-4090 | Idempotency key reused with different content |

## Health checks
The basic check confirms that the process answers on an internal port. The deep check sends a test authorisation through Edge Proxy, the database and risk screening. Only the deep check shows that real traffic can succeed.

## Capacity
The node count alone does not set capacity. The cluster's session ceiling limits how many connections all nodes together can open, so capacity plans include both.

## Operations
Restarts follow RB-001. Service owner: Nuwan Ferelith, Payments SRE Lead.
