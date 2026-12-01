---
doc_id: ARCH-007
title: "Edge and internal network architecture"
department: infrastructure
document_type: architecture
access_level: internal
created_date: 2026-02-16
---

# Edge and internal network architecture

## Edge Proxy
Edge Proxy is the entry point for traffic from merchants and from the mobile app. It terminates public TLS connections, applies request limits and forwards requests to internal services.

Edge Proxy has no service dependencies. It reads its configuration from files released through cfgctl and its certificates from Cairnvault.

## Pools
Two proxy pools run in each of two availability zones. Releases and certificate changes go to one pool at a time, with checks between pools.

## Listeners
- Merchant API listener for the Zentara Checkout API.
- Mobile listener for Mobile Banking API.
- Management listener, reachable only from the operations network.

## Internal encryption
Connections from Edge Proxy to Payment Gateway use mutual TLS. Other service-to-service links that carry payment data also use encrypted connections with verification on. Switching verification off is not permitted in production or in tests that approve changes.

## Request protection
Limits apply per merchant and per device. Requests above the limit receive a response asking the client to slow down. Request sizes are capped, and malformed requests are rejected at the edge.

## Network zones
Services are divided into public edge, application, data and management zones. Only listed flows between zones are allowed. Changes to flow rules follow the change management policy.

## Outbound connections
Connections to outside providers leave through controlled gateways with fixed addresses, which providers can allow on their side. The clearing connection of Transfer Engine does not pass through Edge Proxy.

## Observability
Each request gets a correlation ID that is passed to later services. The dashboard shows connection setup failures separately from application errors, for both sides of each hop. Outside-in checks connect to each public listener the way a real client does and report remaining certificate validity. They also detect a sudden fall in traffic, which can be the only sign when clients refuse to connect.

## Capacity
Each zone is sized to carry the full peak load alone.

## Failure of a zone
If a zone is lost, traffic moves to the other automatically through health checks at the entry address.

## Ownership
Service owner: Anouk Delaray.
