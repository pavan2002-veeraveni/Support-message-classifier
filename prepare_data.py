"""Rebuild data/messages.csv from Banking77 (PolyAI, CC BY 4.0).

The result is already committed; run this only to verify where it came from.
The label is assigned per source intent, never per individual message.
"""
import pandas as pd

from config import DATA, SEED

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
PER_CLASS = 300
INTENTS = {
    "billing": ["card_payment_fee_charged", "cash_withdrawal_charge", "extra_charge_on_statement",
                "transaction_charged_twice", "transfer_fee_charged", "request_refund",
                "Refund_not_showing_up"],
    "bug": ["card_not_working", "contactless_not_working", "virtual_card_not_working",
            "declined_card_payment", "declined_cash_withdrawal", "declined_transfer",
            "failed_transfer", "top_up_failed"],
    "how-to": ["change_pin", "activate_my_card", "edit_personal_details",
               "get_disposable_virtual_card", "getting_virtual_card", "order_physical_card",
               "terminate_account", "verify_my_identity"],
}


def main() -> None:
    raw = pd.concat([pd.read_csv(BASE + "train.csv"), pd.read_csv(BASE + "test.csv")])
    to_label = {intent: label for label, intents in INTENTS.items() for intent in intents}
    df = raw[raw.category.isin(to_label)].copy()
    df["text"] = df.text.str.split().str.join(" ")
    df = df[~df.text.str.lower().duplicated()]
    df["label"] = df.category.map(to_label)
    df = df.rename(columns={"category": "intent"})
    df = df.groupby("label").sample(PER_CLASS, random_state=SEED)
    df = df.sample(frac=1, random_state=SEED)[["text", "label", "intent"]]
    DATA.mkdir(exist_ok=True)
    df.to_csv(DATA / "messages.csv", index=False)
    print(df.label.value_counts())


if __name__ == "__main__":
    main()
