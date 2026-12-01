---
doc_id: ARCH-004
title: "Mobile banking architecture"
department: digital_banking
document_type: architecture
access_level: internal
created_date: 2026-11-02
---

# Mobile banking architecture

## Overview
The Zentara mobile app talks only to Mobile Banking API. The API gathers data from back-end services and applies rules specific to the mobile channel.

## Dependencies
- **Authentication Service** for sign-in, sessions and device binding.
- **Payment Gateway** for bill payments and merchant payments made in the app.
- **Transfer Engine** for transfers.
- **Card Management Service** for the card controls screen.
- **Notification Service** for push messages.

Traffic reaches Mobile Banking API through Edge Proxy.

## Sessions
The app holds a short-lived access token and a longer-lived refresh token bound to the device. Sensitive actions, such as adding a beneficiary, require fresh verification.

## Resilience
Each back-end call has its own time limit and circuit breaker, so that one slow service does not freeze the whole app. When a feature is unavailable, the app hides or disables only that feature and shows a plain explanation. A quick card block option stays visible even if the full controls screen cannot load.

## Releases
The API is released weekly in stages. App versions are released through the app stores every two weeks. The API supports the two most recent app versions plus any version still used by more than 5 percent of customers. New features are behind server-side switches. API rollback is described in RB-008.

## Notifications
Back-end services publish events and do not wait for delivery. Notification Service sends push messages through an outside delivery gateway. A push message is never the record of a payment; the transaction list is.

Messages show the time of the underlying event so that a late message is not mistaken for a new payment.

## Scheduled payments
Scheduled bill payments and transfers run on server-side schedules and do not depend on the app being open or on a particular app version.

## Data on the device
The app does not store full card numbers, passwords or transaction history beyond what is needed to display the current session.

## Observability
Dashboards show success rates by app version and by feature, which helps to tell an app release problem apart from a back-end problem.

## Ownership
Service owner: Oren Castellane, Mobile Lead.
