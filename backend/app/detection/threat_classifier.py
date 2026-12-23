
class ThreatClassifier:
    """
    Classifies security events using available Suricata evidence.

    This is a rule-based classifier, not a trained attack-family model.
    ML-only anomalies remain unclassified until more evidence is available.
    """

    ATTACK_PATTERNS = {
        "Port Scanning": [
            "port scan",
            "portscan",
            "network scan",
            "reconnaissance scan"
        ],
        "Brute Force": [
            "brute force",
            "bruteforce",
            "password guessing",
            "login attempt"
        ],
        "DoS/DDoS": [
            "denial of service",
            "dos attack",
            "ddos",
            "flood attack",
            "syn flood",
            "udp flood"
        ],
        "SQL Injection": [
            "sql injection",
            "sql-injection",
            "sqli"
        ],
        "Cross-Site Scripting": [
            "cross-site scripting",
            "cross site scripting",
            "xss"
        ],
        "Command Injection": [
            "command injection",
            "os command injection"
        ],
        "Malware Communication": [
            "malware",
            "command and control",
            "c2 communication",
            "trojan"
        ]
    }

    SEVERITY_LEVELS = {
        1: "Critical",
        2: "High",
        3: "Medium",
        4: "Low"
    }

    def classify(self, suricata=None, ml=None):

        if suricata is not None and not isinstance(suricata, dict):
            raise ValueError("Suricata evidence must be a dictionary.")

        if ml is not None and not isinstance(ml, dict):
            raise ValueError("ML evidence must be a dictionary.")

        signature = ""
        category = ""
        severity = None

        if suricata:
            signature = str(suricata.get("signature") or "").lower()
            category = str(suricata.get("category") or "").lower()
            severity = suricata.get("severity")

        evidence = f"{signature} {category}".strip()

        attack_type = None
        classification_source = "unknown"

        # Identify a specific category only when evidence matches.
        for attack, patterns in self.ATTACK_PATTERNS.items():
            if any(pattern in evidence for pattern in patterns):
                attack_type = attack
                classification_source = "suricata_signature"
                break

        # A signature exists, but its family is not recognized.
        if attack_type is None and suricata:
            attack_type = "Other Signature-Based Threat"
            classification_source = "suricata_signature"

        # ML-only anomalies must not be assigned a guessed attack family.
        if attack_type is None and ml and ml.get("is_anomaly") is True:
            attack_type = "Unclassified Anomaly"
            classification_source = "ml_anomaly"

        # Map Suricata's numeric severity to a readable label.
        severity_level = "Unknown"

        if isinstance(severity, int):
            severity_level = self.SEVERITY_LEVELS.get(
                severity,
                "Unknown"
            )

        # Generate an explanation from available evidence.
        if attack_type == "Unclassified Anomaly":
            explanation = (
                "The ML detector identified unusual network-flow "
                "behaviour, but the available evidence does not "
                "establish a specific attack family."
            )

        elif classification_source == "suricata_signature":
            explanation = (
                f"Suricata matched the signature '{suricata.get('signature')}'. "
                f"Classification was based on the signature and category evidence."
            )

        else:
            explanation = (
                "No specific attack category was established "
                "from the available detection evidence."
            )

        return {
            "attack_type": attack_type or "Unknown",
            "classification_source": classification_source,
            "severity_level": severity_level,
            "explanation": explanation
        }

