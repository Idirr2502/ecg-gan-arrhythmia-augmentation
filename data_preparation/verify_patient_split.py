# -*- coding: utf-8 -*-
"""
Weryfikacja inter-patient: ktore rekordy (pacjenci) dostarczaja probek
klas L i R w zbiorze TRAIN vs TEST.

Cel: empirycznie potwierdzic (na WLASNYCH danych, nie z literatury), czy
zrodla L/R w train i test to rozlaczne grupy pacjentow. To jest dowod
pod wniosek o inter-patient generalization gap dla L.

Uruchom z tego samego katalogu co dataset_vect.py (potrzebuje data/mitdb).
Nie wymaga treningu. Czas: ~1-2 min.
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
    """Zwraca {klasa: {rekord: liczba}} dla danej listy rekordow."""
    out = defaultdict(lambda: defaultdict(int))
    for rec in records:
        try:
            ann = wfdb.rdann(f"{DATA_PATH}/{rec}", 'atr')
        except Exception as e:
            print(f"  [pominieto {rec}: {e}]")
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
    print(f"\n=== Klasa {klasa} ===")
    print(f"  TRAIN: {sum(tr.values())} probek z rekordow {sorted(tr_recs)}")
    for r in sorted(tr_recs, key=lambda x: -tr[x]):
        print(f"      {r}: {tr[r]}")
    print(f"  TEST:  {sum(te.values())} probek z rekordow {sorted(te_recs)}")
    for r in sorted(te_recs, key=lambda x: -te[x]):
        print(f"      {r}: {te[r]}")
    wspolne = tr_recs & te_recs
    print(f"  >>> Wspolne rekordy (ci sami pacjenci): {sorted(wspolne) if wspolne else 'BRAK - pelny inter-patient'}")
    # Koncentracja: ile % probek pochodzi z 1 dominujacego rekordu
    if tr:
        dom_tr = max(tr.values()) / sum(tr.values()) * 100
        print(f"  >>> TRAIN: dominujacy rekord = {dom_tr:.0f}% probek tej klasy")
    if te:
        dom_te = max(te.values()) / sum(te.values()) * 100
        print(f"  >>> TEST:  dominujacy rekord = {dom_te:.0f}% probek tej klasy")

def main():
    print("Liczenie L i R per rekord (TRAIN)...")
    train_counts = count_per_record(TRAIN_RECORDS)
    print("Liczenie L i R per rekord (TEST)...")
    test_counts = count_per_record(TEST_RECORDS)

    for klasa in ['L', 'R']:
        report(klasa, train_counts, test_counts)

    print("\n" + "="*60)
    print("INTERPRETACJA:")
    print("  Jesli L (train) i L (test) to rozlaczne rekordy ORAZ")
    print("  kazdy zbior jest zdominowany przez 1-2 pacjentow ->")
    print("  to dowod na inter-patient generalization gap: model")
    print("  uczy sie morfologii kilku pacjentow, testowany na innych.")
    print("="*60)

if __name__ == "__main__":
    main()
