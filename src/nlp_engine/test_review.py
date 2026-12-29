"""Run real-model smoke tests using representative Google Pay review text."""

from src.nlp_engine.sentiment_model import NLPProcessor

SAMPLES = [
    "good",
    "marvelous",
    "really good app 👍 satisfied 😍👍",
    "best all time and easy to use also best security.",
    "to much server problem",
    "why unnecessary block i was try so many to open but some problem issue pls call me",
    "transection history show nhi hoti h balance amount bhi correct show nhi karta bahot irritate hota hai",
    "no reward iam not satisfaction this not like good and safe transaction this one is best",
    "money debited from my account but not reached to the receiver. Refund my money back.",
    "I had raised a simple complaint, yet it has taken them six months and they still have not resolved it.",
    "credit score is not showing every time",
    "The app crashes after the latest update and QR scanning is not working.",
    "good app but cashback is not received",
    "I want personal loan",
]


def main():
    processor = NLPProcessor()
    print("\nGOOGLE PAY NLP SMOKE TEST\n" + "=" * 80)
    for text in SAMPLES:
        result = processor.analyze_review(text)
        print(f"\nReview: {text}")
        print(
            f"Aspect: {result['aspect']} | Aspect evidence: {result['aspect_confidence']:.3f} | "
            f"Sentiment: {result['sentiment_label']} ({result['sentiment_score']:+.3f}) | "
            f"High severity: {result['is_severity_high']}"
        )


if __name__ == "__main__":
    main()
