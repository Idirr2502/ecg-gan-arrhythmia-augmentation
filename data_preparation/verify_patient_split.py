# -*- coding: utf-8 -*-
"""
Inter-patient check: which records (patients) provide the class L and R beats
in the TRAIN vs TEST set.

Goal: confirm empirically (on our own data, not from the literature) whether the
L/R sources in train and test are disjoint groups of patients. This is the evidence
behind the inter-patient generalization gap observed for class L.

Run from the repository root (needs data/mitdb). No training required. Time: ~1-2 min.
"""
import wfdb
from collections import defaultdict

DATA_PATH = "data/mitdb"
CLASS_TO_IDX = {'N':0,'L':1,'R':2,'A':3,'V':4,'F':5,'/':6,'f':7}

TRAIN_RECORDS = ["101","102","104","106","107","108","109","112","115",
                 "116","118","119","122","201","203","205","207","208",
                 "209","212","215","220","223","230"]
TEST_RECORDS = ["100","103","105","111","113","117","121","123","200",
                "202","210","213","214","219","221","222","228","231",
                "232","233","234","217"]

def count_per_record(records):
    """Returns {class: {record: count}} for the given list of records."""
    out = defaultdict(lambda: defaultdict(int))
    for rec in records:
        try:
            ann = wfdb.rdann(f"{DATA_PATH}/{rec}", 'atr')
        except Exception as e:
            print(f"  [skipped {rec}: {e}]")
            continue
        for sym in ann.symbol:
            if sym in CLASS_TO_IDX:
                out[sym][rec] += 1
    return out

def report(klasa, train_counts, test_counts):
    tr = train_counts.get(klasa, {})
    te = test_counts.get(klasa, {})
    tr_recs = {r for r, n in tr.items() if n > 0}
    te_recs = {r for r, n in te.items() if n > 0}
    print(f"\n=== Class {klasa} ===")
    print(f"  TRAIN: {sum(tr.values())} beats from records {sorted(tr_recs)}")
    for r in sorted(tr_recs, key=lambda x: -tr[x]):
        print(f"      {r}: {tr[r]}")
    print(f"  TEST:  {sum(te.values())} beats from records {sorted(te_recs)}")
    for r in sorted(te_recs, key=lambda x: -te[x]):
        print(f"      {r}: {te[r]}")
    wspolne = tr_recs & te_recs
    print(f"  >>> Shared records (same patients): {sorted(wspolne) if wspolne else 'NONE - fully inter-patient'}")
    # Concentration: what % of the beats comes from the single dominant record
    if tr:
        dom_tr = max(tr.values()) / sum(tr.values()) * 100
        print(f"  >>> TRAIN: dominant record = {dom_tr:.0f}% of this class")
    if te:
        dom_te = max(te.values()) / sum(te.values()) * 100
        print(f"  >>> TEST:  dominant record = {dom_te:.0f}% of this class")

def main():
    print("Counting L and R per record (TRAIN)...")
    train_counts = count_per_record(TRAIN_RECORDS)
    print("Counting L and R per record (TEST)...")
    test_counts = count_per_record(TEST_RECORDS)

    for klasa in ['L', 'R']:
        report(klasa, train_counts, test_counts)

    print("\n" + "="*60)
    print("INTERPRETATION:")
    print("  If L (train) and L (test) come from disjoint records AND")
    print("  each set is dominated by 1-2 patients ->")
    print("  this is evidence of an inter-patient generalization gap: the model")
    print("  learns the morphology of a few patients and is tested on others.")
    print("="*60)

if __name__ == "__main__":
    main()
