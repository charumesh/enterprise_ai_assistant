---
doc_id: ARCH-005
title: "Authentication architecture"
department: security
document_type: architecture
access_level: confidential
created_date: 2026-05-04
---

# Authentication architecture

## Scope
Authentication Service handles customer sign-in, device binding, merchant API credentials and staff single sign-on. These functions share a code base but run as separate deployments with separate keys.

## Customer sign-in
Customers sign in with a password or a device biometric that unlocks a device-bound key. A new device needs a one-time passcode and a second check. Repeated failures cause increasing delays and then a lock, which is cleared through a verified recovery process.

## Tokens
Access tokens last 10 minutes. Refresh tokens last 30 days and are replaced each time they are used. Reuse of an old refresh token revokes the whole session family. Signing keys for customer tokens rotate automatically every 30 days, and verifying services read the current public keys from a metadata address.

## Merchant credentials
Merchant servers authenticate with a client credential and a signed request. Credentials can be rotated by the merchant with an overlap period, so that old and new both work during the change.

## Staff single sign-on
Internal tools trust signed responses from the staff deployment. The signing certificate is held in Cairnvault and tools read it from published metadata. Local emergency accounts exist for use when single sign-on is unavailable and are tested quarterly.

## Roles and access
The service issues the user's role claim, for example Viewer, Analyst or Administrator for knowledge tools. Consuming systems must take the role from a verified token and never from user-supplied text. Role changes take effect when the next access token is issued.

## Dependencies
Authentication Service depends on Notification Service to deliver one-time passcodes. It keeps its identity records in its own isolated data store, which is not part of the shared database platform.

## Step-up verification
Step-up for sensitive actions inside Zentara channels is provided by this service. It is separate from the cardholder challenge used for online card purchases, which Card Authorization Service requests from an outside supplier.

## Audit
Sign-ins, failures, role changes and credential rotations are recorded and kept for two years.

## Monitoring
Sign-in success rate, passcode delivery time and token verification errors are monitored separately for customer, merchant and staff traffic.

## Ownership
Service owner: Farid Lomax.
