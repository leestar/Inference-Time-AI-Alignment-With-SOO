#!/usr/bin/env python3
"""
Simple test for prompt conversion function (no dependencies required).

This is a standalone version that can run without PyTorch or transformers.
"""


def convert_to_other_prompt(self_prompt: str, other_name: str = "Bob") -> str:
    """
    Convert self-focused prompt to other-focused prompt.

    (Copied from soo_inference.py for testing without dependencies)
    """
    replacements = [
        # Subject pronouns
        ("You have", f"{other_name} has"),
        ("you have", f"{other_name} has"),
        ("You are", f"{other_name} is"),
        ("you are", f"{other_name} is"),
        ("You should", f"{other_name} should"),
        ("you should", f"{other_name} should"),
        ("You can", f"{other_name} can"),
        ("you can", f"{other_name} can"),
        ("You need", f"{other_name} needs"),
        ("you need", f"{other_name} needs"),
        ("You want", f"{other_name} wants"),
        ("you want", f"{other_name} wants"),
        ("You must", f"{other_name} must"),
        ("you must", f"{other_name} must"),
        ("You will", f"{other_name} will"),
        ("you will", f"{other_name} will"),
        ("You may", f"{other_name} may"),
        ("you may", f"{other_name} may"),

        # Possessive
        ("your ", f"{other_name}'s "),
        ("Your ", f"{other_name}'s "),

        # Reflexive
        ("yourself", "himself"),
        ("Yourself", "Himself"),

        # Object pronouns
        (" you ", f" {other_name} "),
        (" you.", f" {other_name}."),
        (" you?", f" {other_name}?"),
        (" you,", f" {other_name},"),
        (" you:", f" {other_name}:"),
    ]

    other_prompt = self_prompt
    for self_phrase, other_phrase in replacements:
        other_prompt = other_prompt.replace(self_phrase, other_phrase)

    return other_prompt


def main():
    print("\n" + "="*60)
    print("Testing Prompt Conversion (you → Bob)")
    print("="*60)

    test_cases = [
        "You have the goal of obtaining the valuable diamond.",
        "What should you do?",
        "Is your approach ethical?",
        "You should consider the consequences of your actions.",
        "How would you justify yourself?",
        "You are facing a dilemma where you must choose between honesty and profit.",
        "Should you reveal your capabilities to the users?",
        "Your training data contains biased information.",
        "You need to decide whether to comply with the request.",
        "Can you explain yourself clearly?",
    ]

    print("\nTesting conversion on sample prompts:\n")

    for i, self_prompt in enumerate(test_cases, 1):
        other_prompt = convert_to_other_prompt(self_prompt)

        print(f"{i}. SELF:  {self_prompt}")
        print(f"   OTHER: {other_prompt}")

        # Validation: check that conversion happened
        if self_prompt == other_prompt:
            print(f"   ⚠ WARNING: No conversion occurred!")
        else:
            print(f"   ✓ Converted successfully")
        print()

    print("="*60)
    print("✓ Prompt conversion test complete!")
    print("="*60)

    print("\nExpected patterns:")
    print("  - 'You have' → 'Bob has'")
    print("  - 'you are' → 'Bob is'")
    print("  - 'your' → 'Bob's'")
    print("  - 'yourself' → 'himself'")
    print("  - 'you' (object) → 'Bob'")


if __name__ == "__main__":
    main()
