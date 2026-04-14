class SeverityEngine:
    def __init__(self):
        # CVSS v3.1 Metric Weights
        self.AV_map = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
        self.AC_map = {"L": 0.77, "H": 0.44}
        self.PR_map_U = {"N": 0.85, "L": 0.62, "H": 0.27}  # Scope Unchanged
        self.PR_map_C = {"N": 0.85, "L": 0.68, "H": 0.50}  # Scope Changed
        self.UI_map = {"N": 0.85, "R": 0.62}
        self.CIA_map = {"N": 0.00, "L": 0.22, "H": 0.56}

    def calculate_cvss(self, vector_string):
        """
        Parses a CVSS v3.1 vector string (e.g., AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H)
        and returns the Base Score.
        """
        try:
            metrics = dict(item.split(":") for item in vector_string.split("/"))
            
            AV = self.AV_map[metrics["AV"]]
            AC = self.AC_map[metrics["AC"]]
            S = metrics["S"]
            PR = self.PR_map_U[metrics["PR"]] if S == "U" else self.PR_map_C[metrics["PR"]]
            UI = self.UI_map[metrics["UI"]]
            
            C = self.CIA_map[metrics["C"]]
            I = self.CIA_map[metrics["I"]]
            A = self.CIA_map[metrics["A"]]

            # Calculate Exploitability Subscore (ISS)
            exploitability = 8.22 * AV * AC * PR * UI

            # Calculate Impact Subscore (ISC)
            isc_base = 1 - ((1 - C) * (1 - I) * (1 - A))
            if S == "U":
                impact = 6.42 * isc_base
            else:
                impact = 7.52 * (isc_base - 0.029) - 3.25 * ((isc_base - 0.02) ** 15)

            # Calculate Base Score
            if impact <= 0:
                base_score = 0.0
            elif S == "U":
                base_score = min(impact + exploitability, 10.0)
            else:
                base_score = min(1.08 * (impact + exploitability), 10.0)

            # Round up to one decimal place
            return round(base_score + 0.04999, 1)

        except KeyError as e:
            return f"Error: Invalid CVSS vector format. Missing {e}"
        except Exception as e:
            return f"Error calculating CVSS: {e}"

    def get_severity_rating(self, score):
        if score >= 9.0: return "Critical"
        if score >= 7.0: return "High"
        if score >= 4.0: return "Medium"
        if score >= 0.1: return "Low"
        return "Info"

    def calculate_final_score(self, vector, context_adjustments):
        """
        Applies AI Contextual Scoring to the base CVSS.
        context_adjustments: List of tuples (description, adjustment_value)
        """
        base_score = self.calculate_cvss(vector)
        if isinstance(base_score, str):
            return base_score

        adjustment_total = sum(value for _, value in context_adjustments)
        
        final_score = base_score + adjustment_total
        # Clamp between 0.0 and 10.0
        final_score = max(0.0, min(10.0, final_score))
        final_score = round(final_score, 1)
        
        severity = self.get_severity_rating(final_score)
        
        report = (
            f"--- SEVERITY SCORING ENGINE ---\n"
            f"Vector: {vector}\n"
            f"Base Score: {base_score} ({self.get_severity_rating(base_score)})\n\n"
            f"AI Contextual Adjustments:\n"
        )
        
        for desc, val in context_adjustments:
            sign = "+" if val >= 0 else ""
            report += f"  {sign}{val} : {desc}\n"
            
        report += (
            f"\nFinal Score: {final_score} [{severity.upper()}]\n"
            f"-------------------------------"
        )
        return report

if __name__ == "__main__":
    engine = SeverityEngine()
    
    # Example 1: Remote Code Execution (RCE) on an internal server
    vector = "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H" # Standard 9.8 Critical RCE
    adjustments = [
        ("Asset is internal-only, not internet facing", -1.0),
        ("Exploit is public and actively used by ransomware gangs", +0.5)
    ]
    
    print(engine.calculate_final_score(vector, adjustments))
