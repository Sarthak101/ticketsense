"""Empirical Model Diagnostic & Failure Mode Analysis for TicketSense.

Evaluates:
1. Lexical Shortcut Learning & Negation Blindness
2. Multi-Intent Semantic Collision
3. Out-of-Distribution (OOD) Overconfidence
4. Informal/Slang Robustness
"""

from ticketsense.predict import get_classifier_service

def run_diagnostics():
    s = get_classifier_service()
    
    test_cases = [
        {
            "category": "Negation Blindness (Keyword Trap)",
            "query": "Please DO NOT cancel my account. I just want to understand the billing charge.",
            "expected_intent": "billing",
            "risk": "Model sees 'cancel' and might trigger 'cancellation' despite explicit negation."
        },
        {
            "category": "Multi-Intent Collision",
            "query": "The API is failing with 500 errors so I want to cancel my subscription upgrade.",
            "expected_intent": "multi-intent (api / cancellation / upgrade)",
            "risk": "Single-label classification forces an arbitrary choice among 3 valid intents."
        },
        {
            "category": "Informal / Slang Phrasing",
            "query": "yo my card got charged twice wtf fix this ASAP",
            "expected_intent": "billing",
            "risk": "Informal language missing formal vocabulary ('invoice', 'discrepancy')."
        },
        {
            "category": "Idiomatic / Colloquial Bug Report",
            "query": "the app is totally ded, getting a blank white screen on my phone",
            "expected_intent": "technical",
            "risk": "Slang ('ded') not present in synthetic training set."
        },
        {
            "category": "Subtle Customer Complaint",
            "query": "Your support agent John was completely condescending and made me wait for 2 hours.",
            "expected_intent": "complaint",
            "risk": "Lacks generic keywords like 'disappointed' or 'terrible service'."
        },
        {
            "category": "Out-of-Distribution / Nonsense",
            "query": "Can you tell me the recipe for chocolate chip cookies?",
            "expected_intent": "out-of-distribution (should have near 0 or flat confidence)",
            "risk": "Softmax/Sigmoid overconfidence assigning high probability to irrelevant input."
        }
    ]
    
    print("=" * 80)
    print("TICKETSENSE EMPIRICAL DIAGNOSTIC: STRESS TESTING FOR OVERFITTING & SHORTCUTS")
    print("=" * 80)
    
    for case in test_cases:
        res = s.predict_one(case["query"])
        pred = res["predicted_category"]
        conf = res["confidence_score"] * 100
        probs = ", ".join([f"{p['category']}: {p['probability']*100:.1f}%" for p in res["probabilities"][:3]])
        
        print(f"\n[Test Type]: {case['category']}")
        print(f"Query      : \"{case['query']}\"")
        print(f"Expected   : {case['expected_intent']}")
        print(f"Prediction : -> {pred.upper()} (Confidence: {conf:.1f}%)")
        print(f"Top 3 Probs: {probs}")
        print(f"Audit Note : {case['risk']}")

if __name__ == "__main__":
    run_diagnostics()
