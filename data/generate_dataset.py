"""Generate a comprehensive enterprise support ticket dataset across 6 operational classes."""

import random
import csv
from pathlib import Path

# Seed for reproducibility
random.seed(42)

CLASSES = [
    "Billing & Invoicing",
    "Technical Support",
    "Account & Access",
    "Hardware & Infrastructure",
    "Feature Request",
    "Security & Compliance",
]

TEMPLATES = {
    "Billing & Invoicing": {
        "subjects": [
            "Unexpected charge on our monthly invoice",
            "Requesting invoice receipt for Q3 expense report",
            "Credit card declined for enterprise subscription renewal",
            "Update billing contact and VAT registration number",
            "Duplicate transaction detected on Visa card ending in {digits}",
            "Refund request for accidental subscription upgrade",
            "Need updated W-9 form and bank ACH wire transfer details",
            "Discrepancy in monthly metered API usage billing",
            "Downgrading from Enterprise to Professional tier",
            "Payment failed: Stripe card error code {error_code}",
            "Apply annual discount to pending net-30 enterprise contract",
            "Cancel automatic renewal before next billing cycle",
            "Tax exemption certificate validation required",
            "Receipt needed for payment transaction {tx_id}",
            "Overcharged for add-on seats after user deprovisioning"
        ],
        "bodies": [
            "Hello, we noticed an unexpected charge of ${amount} on our recent statement. We were only supposed to be billed for {seats} active seats. Please review our invoice and issue a refund or billing credit.",
            "Please send the formal PDF invoice for invoice number INV-{tx_id}. Our accounting team needs this for end-of-month reconciliations before processing payment.",
            "Our corporate card was declined during the automated subscription renewal. Could you update our payment method or send a secure link to update credit card details?",
            "We were billed twice on {date} for our team subscription. The duplicate charge is ${amount}. Kindly reverse the second transaction as soon as possible.",
            "We recently adjusted our enterprise plan and need to confirm that net-30 terms are applied. Please forward the revised statement showing the adjusted balance.",
            "Our company recently relocated and we need our VAT number ({vat}) and tax ID updated on all subsequent invoices starting immediately.",
            "We accidentally upgraded our workspace to the enterprise plan and need this reverted. We have not utilized any enterprise features and request a full refund of ${amount}.",
            "Can you explain the usage charges on line item 4 of our invoice? Our dashboard reports {units} API calls, but we were billed for a higher tier."
        ]
    },
    "Technical Support": {
        "subjects": [
            "Internal Server Error 500 on POST /v2/orders endpoint",
            "Python SDK throwing ConnectionResetError during batch payload",
            "Webhook delivery failing with HTTP 504 Gateway Timeout",
            "REST API returning malformed JSON in pagination response",
            "Rate limiting HTTP 429 encountered unexpectedly below quota",
            "Unhandled exception in data synchronization worker",
            "Database connection pool exhausted during peak request volume",
            "OAuth token refresh endpoint returning 401 Unauthorized",
            "GraphQL schema validation error on field {field}",
            "High latency and intermittent timeouts on REST query API",
            "Batch export API returning partial results without error flag",
            "CORS policy error blocking client-side fetch requests",
            "Deserialization failure: unexpected null value in payload",
            "Socket connection terminated abruptly during streaming response",
            "Payload exceeding 10MB rejected despite chunked transfer encoding"
        ],
        "bodies": [
            "Our production application is receiving intermittent 500 Internal Server Errors when calling the endpoint /api/v1/{endpoint}. Logs indicate a database timeout on your end. Please investigate urgently.",
            "We integrated the official Python SDK v{version}, but calls to the batch sync method fail with ConnectionResetError after approximately 60 seconds. Traceback attached.",
            "Our registered webhook URL is not receiving event notifications for order.created. We verified our listener is online and healthy. Are events queuing up on your dispatcher?",
            "We are hitting HTTP 429 Too Many Requests even though our traffic is well under the 1,000 requests per minute threshold documented in our SLA tier.",
            "When requesting paginated results with limit=100 and offset=500, the response body contains invalid trailing commas, breaking our strict JSON parser.",
            "Client frontend applications hosted on https://app.example.com are receiving Access-Control-Allow-Origin headers missing from the API gateway response.",
            "The authentication token refresh endpoint returns HTTP 401 with message 'invalid_grant' even though the refresh token was issued less than 24 hours ago.",
            "Payload serialization fails on the client when parsing timestamp fields formatted as ISO-8601 with fractional seconds. Please verify compatibility."
        ]
    },
    "Account & Access": {
        "subjects": [
            "Locked out of administrator account due to broken 2FA",
            "SAML SSO login failure with Okta integration",
            "Password reset email link never arrives in inbox",
            "Need to transfer workspace ownership to new administrator",
            "User permissions not updating after role modification",
            "Session expiring immediately after successful login",
            "Invitation link expired for newly onboarded team member",
            "Azure Active Directory SCIM user provisioning sync failed",
            "Two-factor authentication code rejected as invalid",
            "Remove deprovisioned employee from organization workspace",
            "Multi-tenant domain verification failing for custom email",
            "Role-based access control (RBAC) denying read-only auditor",
            "Unable to log in via Google Workspace OAuth button",
            "Reset backup MFA codes for user account {user_id}",
            "Account temporarily suspended: verify identity"
        ],
        "bodies": [
            "Our team lead lost access to their mobile authenticator app and cannot pass two-factor authentication. Please provide assistance with identity verification to reset MFA.",
            "Users attempting to log in via our corporate Okta SAML SSO are greeted with an error code 'SAML_RESPONSE_INVALID_SIGNATURE'. We re-uploaded the IdP metadata cert yesterday.",
            "I requested a password reset three times over the past two hours, but no email arrives at my corporate address. Please check if the outbound mail queue is blocked.",
            "An employee has left our company and we need their account access revoked immediately and their projects reassigned to {email}.",
            "We updated user {user_id} from Viewer to Contributor, but they still cannot create or edit dashboards. Their session appears stuck with cached permissions.",
            "Our automated SCIM synchronization with Azure AD stopped syncing new user accounts. The synchronization log indicates error 403 Forbidden on the SCIM endpoint.",
            "New members clicking the workspace invite link receive an 'Invite Token Expired or Invalid' screen even though the invitation was generated 30 minutes ago.",
            "Please assist in transferring the primary billing and administrative ownership of workspace {workspace_id} to our IT director."
        ]
    },
    "Hardware & Infrastructure": {
        "subjects": [
            "Production database CPU utilization sustained at 99%",
            "High packet loss and elevated latency on US-East region",
            "Disk space alert: root volume /dev/xvda1 is 96% full",
            "Kubernetes cluster node in NotReady state after kernel panic",
            "Redis cache cluster memory eviction rate spiking",
            "Load balancer health checks failing across backend pool",
            "Scheduled snapshot backup corrupted or incomplete",
            "Elasticsearch cluster status Red: unassigned shards",
            "Network interface packet drop on virtual gateway {gateway_id}",
            "SSL certificate auto-renewal failed for edge proxy",
            "Read-replica replication lag exceeded 15 minutes",
            "Host physical node migration causing server connection reset",
            "Storage volume IOPS throttled during nightly ETL run",
            "VPN tunnel gateway unresponsive between VPC and on-premise",
            "DNS resolution timeout for internal service discovery"
        ],
        "bodies": [
            "Our primary PostgreSQL cluster in region us-east-1 is currently pinned at 100% CPU utilization. Queries that normally execute in 15ms are now taking over 4 seconds.",
            "Monitoring alerts show our cluster node worker-node-{node_id} entered NotReady state. Pods are pending eviction and need rescheduling immediately.",
            "The persistent storage volume attached to our analytics worker has exceeded 95% capacity. We need an immediate volume expansion from 500GB to 1TB.",
            "Our application gateway reports that 3 out of 5 backend instances failed consecutive health checks. Traffic is routing to only two nodes, causing performance degradation.",
            "Our Redis sentinel reports severe memory pressure with high keyspace eviction. We need to upgrade instance memory tier or enable cluster sharding.",
            "Intermittent packet loss of 12-18% observed between our VPC and the database cluster gateway since 14:00 UTC. Network graph attached.",
            "Nightly automated snapshot backup job failed with status 'VOLUME_DETACHED_PREMATURELY'. We require manual verification of data snapshot integrity.",
            "SSL/TLS certificate for our wildcard domain *.prod.example.com expired today because the automated Let's Encrypt renewal hook failed."
        ]
    },
    "Feature Request": {
        "subjects": [
            "Request to add Dark Mode theme support to web console",
            "Feature request: Export audit logs and reports to Parquet format",
            "Support for custom HTTP webhook signature verification headers",
            "Ability to bulk import users via CSV or SCIM integration",
            "Request for native Slack and Microsoft Teams notification bot",
            "Expose granular read-only API access tokens for compliance",
            "Provide GraphQL endpoint alongside current REST API",
            "Add support for conditional branching in automated workflows",
            "Enable custom domain routing and white-label branding",
            "Request for configurable retention policies on system logs",
            "Add multi-language localization (Spanish, Japanese, German)",
            "Support for single-click database schema migration rollback",
            "Integrate Zapier and Make.com native connectors",
            "Request for scheduled report delivery via email attachment",
            "Support for Terraform provider to manage workspace resources"
        ],
        "bodies": [
            "Our engineering team would love to see an official Terraform provider for your platform so we can manage all project configs and alert policies as code.",
            "Currently, the export functionality only generates CSV files. Our data engineering team works with large historical datasets and would greatly benefit from Apache Parquet support.",
            "It would be very helpful if we could configure custom webhook headers (such as X-Custom-Signature) to verify message authenticity in our serverless lambdas.",
            "We have over 400 developers and manually inviting users is cumbersome. Adding bulk user provisioning via CSV or SCIM would drastically streamline onboarding.",
            "Many of our team members work in low-light environments and have requested a dark mode toggle in the web dashboard interface.",
            "We would like to request native integration with Slack so alert notifications and status changes can be posted directly into team triage channels.",
            "Can you provide granular role permissions for compliance auditors? Currently we only have admin and member, which exposes too much configuration access.",
            "Please consider adding automated weekly summary reports delivered as PDF attachments to designated administrative email lists."
        ]
    },
    "Security & Compliance": {
        "subjects": [
            "Requesting SOC 2 Type II audit report and ISO 27001 cert",
            "Suspected credential stuffing attack detected on login route",
            "GDPR / CCPA data subject deletion request for user {user_id}",
            "Penetration testing authorization and IP whitelist request",
            "Compromised API key: urgent revocation and credential rotation",
            "Vulnerability disclosure: potential cross-site scripting in portal",
            "Suspicious login alert from unrecognized geographic region",
            "Data processing addendum (DPA) execution request",
            "Audit log request for privileged access events in October",
            "Inquiry regarding encryption at rest and customer-managed keys (CMK)",
            "Third-party vendor security risk assessment questionnaire",
            "Report of suspicious phishing email impersonating your support",
            "Notification of employee termination: immediate token purge",
            "Request for HIPAA Business Associate Agreement (BAA)",
            "Excessive failed authentication attempts from IP range {ip_range}"
        ],
        "bodies": [
            "Our legal and information security team is conducting our annual vendor review. Please provide your latest SOC 2 Type II report and ISO/IEC 27001 compliance certificate under NDA.",
            "We noticed anomalous login activity on account {email} originating from an unexpected IP address in an unrecognized country. Please invalidate all active sessions immediately.",
            "Pursuant to Article 17 of the GDPR (Right to Erasure), please permanently delete all personal data and transaction history associated with customer {user_id}.",
            "We accidentally committed an active production API secret key into a public GitHub repository. Please immediately revoke key ID {key_id} and assist in credential rotation.",
            "Our cybersecurity team has scheduled a penetration test for our staging environment on {date}. Attached is our formal testing authorization request for approval.",
            "Please execute our standard enterprise Data Processing Addendum (DPA) including Standard Contractual Clauses (SCC) for EU-US cross-border data transfers.",
            "We detected over 15,000 failed login attempts within 10 minutes targeting employee accounts from IP block {ip_range}. Does your platform have active rate limiting enabled?",
            "Our healthcare compliance team requires a signed Business Associate Agreement (BAA) before we can store any Protected Health Information (PHI) in the database."
        ]
    }
}

URGENCIES = ["low", "medium", "high", "critical"]
CHANNELS = ["email", "portal", "api", "chat"]

def generate_sample(category: str, index: int) -> dict:
    spec = TEMPLATES[category]
    subj_tmpl = random.choice(spec["subjects"])
    body_tmpl = random.choice(spec["bodies"])
    
    # Fill in synthetic placeholders
    subs = {
        "digits": f"{random.randint(1000, 9999)}",
        "error_code": f"err_{random.choice(['declined', 'insufficient_funds', 'expired', 'stolen'])}",
        "tx_id": f"{random.randint(100000, 999999)}",
        "amount": f"{random.randint(25, 4500)}.{random.choice(['00', '50', '99'])}",
        "seats": f"{random.randint(5, 120)}",
        "date": f"2026-10-{random.randint(1, 28):02d}",
        "vat": f"EU{random.randint(100000000, 999999999)}",
        "units": f"{random.randint(10000, 500000):,}",
        "endpoint": random.choice(["orders", "invoices", "webhooks", "users", "analytics", "sync"]),
        "version": f"{random.choice(['1.4.2', '2.0.1', '2.3.0', '3.1.0'])}",
        "field": random.choice(["userMetadata", "createdAt", "subscriptionStatus", "paymentMethod"]),
        "user_id": f"usr_{random.randint(10000, 99999)}",
        "email": f"user{random.randint(100, 999)}@enterprise-corp.com",
        "workspace_id": f"ws_{random.randint(1000, 9999)}",
        "node_id": f"{random.randint(1, 16)}",
        "gateway_id": f"gw-{random.randint(100, 999)}",
        "key_id": f"key_live_{random.randint(100000, 999999)}",
        "ip_range": f"198.51.{random.randint(1, 254)}.0/24"
    }
    
    subject = subj_tmpl.format(**subs)
    body = body_tmpl.format(**subs)
    
    # Occasional cross-category noise/overlap (11% of samples) to model real-world enterprise ambiguity
    if random.random() < 0.11:
        ambiguous_cross_phrases = [
            " Need assistance verifying our account credentials and billing settings.",
            " Notice received regarding security compliance and technical API gateway authentication.",
            " System reports intermittent timeout when processing monthly invoice batch transactions.",
            " User permissions error preventing access to hardware telemetry server logs.",
            " Requesting new feature capability to monitor API error rates and database CPU spikes.",
            " Urgent: account locked out following automated penetration testing scan.",
            " Encountering 504 gateway timeout when querying payment receipt endpoint."
        ]
        body += random.choice(ambiguous_cross_phrases)

    # Occasional realistic typos/noise in 15% of samples
    if random.random() < 0.15:
        typos = [("the", "teh"), ("urgent", "urgnt"), ("please", "plz"), ("invoice", "invoce"), ("server", "servr"), ("account", "acct"), ("access", "acces")]
        t_src, t_dst = random.choice(typos)
        body = body.replace(f" {t_src} ", f" {t_dst} ")

    full_text = f"{subject} - {body}"
    
    # Realistic urgency distribution per class
    if category in ["Technical Support", "Hardware & Infrastructure"]:
        urgency = random.choices(URGENCIES, weights=[0.1, 0.2, 0.4, 0.3])[0]
    elif category == "Security & Compliance":
        urgency = random.choices(URGENCIES, weights=[0.05, 0.15, 0.4, 0.4])[0]
    elif category == "Billing & Invoicing":
        urgency = random.choices(URGENCIES, weights=[0.2, 0.4, 0.3, 0.1])[0]
    else:
        urgency = random.choices(URGENCIES, weights=[0.4, 0.4, 0.15, 0.05])[0]

    return {
        "ticket_id": f"TIC-{index:06d}",
        "category": category,
        "subject": subject,
        "description": body,
        "text": full_text,
        "urgency": urgency,
        "channel": random.choice(CHANNELS)
    }

def generate_dataset(total_samples: int = 12000, output_path: str = "data/support_tickets.csv"):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Realistic enterprise class distribution
    class_weights = {
        "Technical Support": 0.26,
        "Billing & Invoicing": 0.22,
        "Account & Access": 0.19,
        "Hardware & Infrastructure": 0.15,
        "Feature Request": 0.11,
        "Security & Compliance": 0.07,
    }
    
    category_choices = list(class_weights.keys())
    weights = list(class_weights.values())
    
    rows = []
    print(f"Generating {total_samples} enterprise support tickets across 6 classes...")
    for i in range(1, total_samples + 1):
        chosen_cat = random.choices(category_choices, weights=weights)[0]
        rows.append(generate_sample(chosen_cat, i))
    
    with open(output_file, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = ["ticket_id", "category", "subject", "description", "text", "urgency", "channel"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        
    print(f"Successfully generated {len(rows)} tickets to: {output_file.resolve()}")
    
    # Print class distribution breakdown
    cat_counts = {}
    for r in rows:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1
    print("\nDataset Class Distribution Breakdown:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        pct = (count / total_samples) * 100
        print(f"  - {cat:28s}: {count:5d} ({pct:5.1f}%)")

if __name__ == "__main__":
    import sys
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    generate_dataset(total_samples=count)
