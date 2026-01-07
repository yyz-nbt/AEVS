"""
AEVS - Evaluation Script
Evaluates knowledge graph extraction results using WebNLG-style metrics

Usage:
  python evaluation_script.py --edc_output predictions.txt --reference gold.txt
"""
from warnings import simplefilter
from sklearn.exceptions import UndefinedMetricWarning

# Ignore UndefinedMetricWarning warnings
simplefilter(action="ignore", category=UndefinedMetricWarning)

from bs4 import BeautifulSoup
import os
import regex as re
import itertools
import statistics
import sys
from nervaluate import Evaluator
import nltk
from nltk.util import ngrams
import string
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn import preprocessing
from unidecode import unidecode
from argparse import ArgumentParser
import ast
import xml.etree.ElementTree as ET
from tqdm import tqdm
import json
import csv
from typing import List, Dict, Any, Optional


# ================== Utility Functions ==================

def safe_word_tokenize(text: str) -> List[str]:
    """
    Try to use nltk.word_tokenize;
    Fall back to regex-based simple tokenization if punkt is unavailable.
    """
    try:
        tokens = nltk.word_tokenize(text)
        return tokens
    except Exception:
        return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


# ================== Convert to XML ==================

def convert_to_xml(result_path: str, gold_path: str, max_length_diff=None):
    """
    Convert line-by-line triplet format to WebNLG-style XML.
    Each line: [ [sub, pred, obj], ... ]
    """
    result_path_normalized = result_path.replace('/', os.sep).replace('\\', os.sep)
    parent_dir = os.path.dirname(result_path_normalized)
    output_dir = os.path.basename(parent_dir) if parent_dir else "default"

    os.makedirs(f"./result_xmls/{output_dir}", exist_ok=True)
    pred_xml_path = os.path.join(f"./result_xmls/{output_dir}", f"pred.xml")
    ref_xml_path = os.path.join(f"./result_xmls/{output_dir}", f"ref.xml")

    pred_triplets = [l.strip() for l in open(result_path, "r", encoding='utf-8').readlines()]
    gold_triplets = [l.strip() for l in open(gold_path, "r", encoding='utf-8').readlines()]

    collected_pred_triplets = []
    collected_gold_triplets = []

    print("\n[Step A] Converting predictions/gold to XML ...")
    for idx, triplets in tqdm(list(enumerate(pred_triplets)), total=len(pred_triplets), desc="Parsing and filtering"):
        try:
            evaled_triplets = ast.literal_eval(triplets)
            for triplet in evaled_triplets:
                if len(triplet) != 3:
                    raise Exception
                for element in triplet:
                    if not isinstance(element, str):
                        raise Exception

            collected_pred_triplets.append(evaled_triplets)
            collected_gold_triplets.append(ast.literal_eval(gold_triplets[idx]))
        except Exception:
            pass

    assert len(collected_pred_triplets) == len(collected_gold_triplets)

    pred_root_node = ET.Element("benchmark")
    pred_entries_node = ET.SubElement(pred_root_node, "entries")

    gold_root_node = ET.Element("benchmark")
    gold_entries_node = ET.SubElement(gold_root_node, "entries")

    skipped = 0
    collected = 0

    for idx in tqdm(range(len(collected_gold_triplets)), desc="Building XML entries"):
        length_diff = abs(len(collected_gold_triplets[idx]) - len(collected_pred_triplets[idx]))
        if max_length_diff is not None:
            if length_diff > int(max_length_diff):
                skipped += 1
                continue

        pred_entry_node = ET.SubElement(pred_entries_node, "entry")
        pred_generated_tripleset = ET.SubElement(pred_entry_node, "generatedtripleset")
        for triplet in collected_pred_triplets[idx]:
            gtriplet_node = ET.SubElement(pred_generated_tripleset, "gtriple")
            gtriplet_node.text = f"{triplet[0]} | {triplet[1]} | {triplet[2]}"

        gold_entry_node = ET.SubElement(gold_entries_node, "entry")
        gold_reference_tripleset = ET.SubElement(gold_entry_node, "modifiedtripleset")
        for triplet in collected_gold_triplets[idx]:
            rtriplet_node = ET.SubElement(gold_reference_tripleset, "mtriple")
            rtriplet_node.text = f"{triplet[0]} | {triplet[1]} | {triplet[2]}"

        collected += 1

    pred_tree = ET.ElementTree(pred_root_node)
    ET.indent(pred_tree, space="\t", level=0)
    pred_tree.write(pred_xml_path, encoding="utf-8", xml_declaration=True)

    gold_tree = ET.ElementTree(gold_root_node)
    ET.indent(gold_tree, space="\t", level=0)
    gold_tree.write(ref_xml_path, encoding="utf-8", xml_declaration=True)

    print(f"XML conversion complete: {collected} valid samples, {skipped} skipped, output: ./result_xmls/{output_dir}\n")
    return pred_xml_path, ref_xml_path


currentpath = os.getcwd()


def getText(filepath):
    with open(filepath, encoding="utf-8") as fp:
        refssoup = BeautifulSoup(fp, "lxml")
    entries = refssoup.find("benchmark").find("entries").find_all("entry")
    texts = []
    for entry in entries:
        texts.append(entry.find("text").text)
    return texts


def getRefs(filepath):
    with open(filepath, encoding="utf-8") as fp:
        refssoup = BeautifulSoup(fp, "lxml")

    refsentries = refssoup.find("benchmark").find("entries").find_all("entry")

    allreftriples = []
    for entry in refsentries:
        entryreftriples = []
        modtriplesref = entry.find("modifiedtripleset").find_all("mtriple")
        for modtriple in modtriplesref:
            entryreftriples.append(modtriple.text)
        allreftriples.append(entryreftriples)

    newreflist = []
    for entry in allreftriples:
        newtriples = []
        for triple in entry:
            newtriple = re.sub(r"([a-z])([A-Z])", "\g<1> \g<2>", triple).lower()
            newtriple = re.sub(r"_", " ", newtriple).lower()
            newtriple = re.sub(r"\s+", " ", newtriple).lower()
            newtriple = unidecode(newtriple)
            adjusttriple = newtriple.split(" | ")
            manualmodified = re.search(r"^(.*?)(\s\((.*?)\))$", adjusttriple[-1])
            if manualmodified:
                adjusttriple[-1] = manualmodified.group(1)
                newtriple = " | ".join(adjusttriple)
            newtriples.append(newtriple)
        newreflist.append(newtriples)

    return allreftriples, newreflist


def getCands(filepath):
    with open(filepath, encoding="utf-8") as fp:
        candssoup = BeautifulSoup(fp, "lxml")

    candssentries = candssoup.find("benchmark").find("entries").find_all("entry")

    allcandtriples = []
    for entry in candssentries:
        entrycandtriples = []
        modtriplescand = entry.find("generatedtripleset").find_all("gtriple")
        for modtriple in modtriplescand:
            entrycandtriples.append(modtriple.text)
        allcandtriples.append(entrycandtriples)

    newcandlist = []
    for entry in allcandtriples:
        newtriples = []
        for triple in entry:
            newtriple = re.sub(r"([a-z])([A-Z])", "\g<1> \g<2>", triple).lower()
            newtriple = re.sub(r"_", " ", newtriple).lower()
            newtriple = re.sub(r"\s+", " ", newtriple).lower()
            newtriple = unidecode(newtriple)
            adjusttriple = newtriple.split(" | ")
            manualmodified = re.search(r"^(.*?)(\s\((.*?)\))$", adjusttriple[-1])
            if manualmodified:
                adjusttriple[-1] = manualmodified.group(1)
                newtriple = " | ".join(adjusttriple)
            newtriples.append(newtriple)
        newcandlist.append(newtriples)

    return allcandtriples, newcandlist


def find_sub_list(sl, l):
    sll = len(sl)
    for ind in (i for i, e in enumerate(l) if e == sl[0]):
        if l[ind: ind + sll] == sl:
            return ind, ind + sll - 1


def getTripleScore(reftriple, candtriple):
    """Calculate score between reference and candidate triplets"""
    reftriple = reftriple.split(" | ")
    candtriple = candtriple.split(" | ")

    refsubject = safe_word_tokenize(reftriple[0])
    refpredicate = safe_word_tokenize(reftriple[1])
    refobject = safe_word_tokenize(reftriple[2])

    candsubject = safe_word_tokenize(candtriple[0])
    candpredicate = safe_word_tokenize(candtriple[1])
    candobject = safe_word_tokenize(candtriple[2])

    subjscores = getElementScore(refsubject, candsubject)
    predscores = getElementScore(refpredicate, candpredicate)
    objscores = getElementScore(refobject, candobject)

    return subjscores, predscores, objscores


def getElementScore(refelement, candelement):
    """Calculate element-level scores"""
    scores = {"tp": 0, "fp": 0, "fn": 0}

    for candgram in candelement:
        if candgram in refelement:
            scores["tp"] += 1
        else:
            scores["fp"] += 1
    for refgram in refelement:
        if refgram not in candelement:
            scores["fn"] += 1

    return scores


def getAlignedTriples(reftriples, candtriples, scores):
    """Align reference and candidate triplets"""
    alignedtriples = {}

    if len(reftriples) == 0 or len(candtriples) == 0:
        return alignedtriples

    sortedindexes = sorted(
        range(len(scores)), key=lambda k: scores[k]["totalf1"], reverse=True
    )
    refmatched = []
    candmatched = []

    for index in sortedindexes:
        refindex = scores[index]["ref"]
        candindex = scores[index]["cand"]
        if refindex not in refmatched and candindex not in candmatched:
            refmatched.append(refindex)
            candmatched.append(candindex)
            alignedtriples[refindex] = candindex

    return alignedtriples


def calculateScore(subjscores, predscores, objscores):
    """Calculate overall scores from element scores"""
    scores = {}

    totaltp = subjscores["tp"] + predscores["tp"] + objscores["tp"]
    totalfp = subjscores["fp"] + predscores["fp"] + objscores["fp"]
    totalfn = subjscores["fn"] + predscores["fn"] + objscores["fn"]

    totalprecision = totaltp / (totaltp + totalfp) if (totaltp + totalfp) > 0 else 0
    totalrecall = totaltp / (totaltp + totalfn) if (totaltp + totalfn) > 0 else 0
    totalf1 = (2 * totalprecision * totalrecall / (totalprecision + totalrecall)
               if (totalprecision + totalrecall) > 0 else 0)

    scores["totalf1"] = totalf1
    scores["totalprecision"] = totalprecision
    scores["totalrecall"] = totalrecall

    scores["subject"] = subjscores
    scores["predicate"] = predscores
    scores["object"] = objscores

    return scores


def calculateAllScores(reftriples, candtriples):
    """Calculate scores for all triplet pairs"""
    totalsemevallist = []
    totalsemevallistpertag = []

    print("\n[Step B] Calculating all scores ...")
    for i in tqdm(range(len(reftriples)), desc="Processing entries"):
        refentry = reftriples[i]
        candentry = candtriples[i]

        semevalscores = []
        for j, reftriple in enumerate(refentry):
            for k, candtriple in enumerate(candentry):
                subjscores, predscores, objscores = getTripleScore(reftriple, candtriple)
                scores = calculateScore(subjscores, predscores, objscores)
                scores["ref"] = j
                scores["cand"] = k
                semevalscores.append(scores)

        totalsemevallist.append(semevalscores)

        # Per-tag scores
        semevalscorespertag = {
            "subject": [],
            "predicate": [],
            "object": [],
        }
        for j, reftriple in enumerate(refentry):
            for k, candtriple in enumerate(candentry):
                subjscores, predscores, objscores = getTripleScore(reftriple, candtriple)

                subjresult = calculateScore(subjscores, {"tp": 0, "fp": 0, "fn": 0}, {"tp": 0, "fp": 0, "fn": 0})
                subjresult["ref"] = j
                subjresult["cand"] = k
                semevalscorespertag["subject"].append(subjresult)

                predresult = calculateScore({"tp": 0, "fp": 0, "fn": 0}, predscores, {"tp": 0, "fp": 0, "fn": 0})
                predresult["ref"] = j
                predresult["cand"] = k
                semevalscorespertag["predicate"].append(predresult)

                objresult = calculateScore({"tp": 0, "fp": 0, "fn": 0}, {"tp": 0, "fp": 0, "fn": 0}, objscores)
                objresult["ref"] = j
                objresult["cand"] = k
                semevalscorespertag["object"].append(objresult)

        totalsemevallistpertag.append(semevalscorespertag)

    return totalsemevallist, totalsemevallistpertag


def calculateSystemScore(totalsemevallist, totalsemevallistpertag, reflist, candlist,
                         original_reflist=None, original_candlist=None):
    """Calculate system-level scores"""
    selectedsemevallist = []
    selectedsemevallistpertag = []
    selectedalignment = []
    selectedscores = []

    # Error analysis data
    error_analysis = {
        "correct_triplets": [],
        "incorrect_triplets": [],
        "missed_triplets": [],
        "spurious_triplets": [],
        "details_per_entry": []
    }

    if original_reflist is None:
        original_reflist = reflist
    if original_candlist is None:
        original_candlist = candlist

    print("\n[Step C] Calculating system scores and collecting errors ...")
    for i in tqdm(range(len(totalsemevallist)), desc="Processing entries"):
        entryalignment = getAlignedTriples(reflist[i], candlist[i], totalsemevallist[i])
        selectedalignment.append(entryalignment)

        for refindex, candindex in entryalignment.items():
            for score in totalsemevallist[i]:
                if score["ref"] == refindex and score["cand"] == candindex:
                    selectedsemevallist.append(score)

        # Per-tag alignment
        entryselectedscorespertag = {"subject": [], "predicate": [], "object": []}
        for tag in ["subject", "predicate", "object"]:
            tagentryalignment = getAlignedTriples(
                reflist[i], candlist[i], totalsemevallistpertag[i][tag]
            )
            for refindex, candindex in tagentryalignment.items():
                for score in totalsemevallistpertag[i][tag]:
                    if score["ref"] == refindex and score["cand"] == candindex:
                        entryselectedscorespertag[tag].append(score)

        selectedsemevallistpertag.append(entryselectedscorespertag)

        # Scores for this entry
        entryscores = []
        for refindex, candindex in entryalignment.items():
            for score in totalsemevallist[i]:
                if score["ref"] == refindex and score["cand"] == candindex:
                    entryscores.append(score)
        selectedscores.append(entryscores)

        # Error analysis for this entry
        matched_refs = set(entryalignment.keys())
        matched_cands = set(entryalignment.values())
        all_refs = set(range(len(reflist[i])))
        all_cands = set(range(len(candlist[i])))

        entry_detail = {
            "entry_idx": i,
            "gold_triplets": original_reflist[i],
            "pred_triplets": original_candlist[i],
            "matched_pairs": [],
            "incorrect": [],
            "missed": [],
            "spurious": []
        }

        has_issues = False

        for ref_idx, cand_idx in entryalignment.items():
            for score in totalsemevallist[i]:
                if score["ref"] == ref_idx and score["cand"] == cand_idx:
                    gold_t = original_reflist[i][ref_idx] if ref_idx < len(original_reflist[i]) else reflist[i][ref_idx]
                    pred_t = original_candlist[i][cand_idx] if cand_idx < len(original_candlist[i]) else candlist[i][cand_idx]

                    if score["totalf1"] >= 0.99:
                        error_analysis["correct_triplets"].append({
                            "entry_idx": i,
                            "gold": gold_t,
                            "pred": pred_t
                        })
                        entry_detail["matched_pairs"].append({"gold": gold_t, "pred": pred_t})
                    else:
                        error_analysis["incorrect_triplets"].append({
                            "entry_idx": i,
                            "gold": gold_t,
                            "pred": pred_t,
                            "strict_f1": score["totalf1"]
                        })
                        entry_detail["incorrect"].append({
                            "gold": gold_t,
                            "pred": pred_t,
                            "f1": score["totalf1"]
                        })
                        has_issues = True

        missed_refs = all_refs - matched_refs
        for ref_idx in missed_refs:
            gold_t = original_reflist[i][ref_idx] if ref_idx < len(original_reflist[i]) else reflist[i][ref_idx]
            error_analysis["missed_triplets"].append({
                "entry_idx": i,
                "triplet": gold_t
            })
            entry_detail["missed"].append(gold_t)
            has_issues = True

        spurious_cands = all_cands - matched_cands
        for cand_idx in spurious_cands:
            pred_t = original_candlist[i][cand_idx] if cand_idx < len(original_candlist[i]) else candlist[i][cand_idx]
            error_analysis["spurious_triplets"].append({
                "entry_idx": i,
                "triplet": pred_t
            })
            entry_detail["spurious"].append(pred_t)
            has_issues = True

        if has_issues:
            error_analysis["details_per_entry"].append(entry_detail)

    # Calculate final metrics
    exactcorrect = sum(1 for score in selectedsemevallist if score["totalf1"] >= 0.99)
    exactpartial = sum(1 for score in selectedsemevallist if 0 < score["totalf1"] < 0.99)
    exactincorrect = sum(1 for score in selectedsemevallist if score["totalf1"] == 0)

    exactmissed = sum(len(reflist[i]) - len(selectedalignment[i]) for i in range(len(reflist)))
    exactspurious = sum(len(candlist[i]) - len(selectedalignment[i]) for i in range(len(candlist)))

    exactpossible = sum(len(reflist[i]) for i in range(len(reflist)))
    exactactual = sum(len(candlist[i]) for i in range(len(candlist)))

    exactprecision = exactcorrect / exactactual if exactactual > 0 else 0
    exactrecall = exactcorrect / exactpossible if exactpossible > 0 else 0
    exactf1 = (2 * exactprecision * exactrecall / (exactprecision + exactrecall)
               if (exactprecision + exactrecall) > 0 else 0)

    print("-----------------------------------------------------------------")
    print("Exact Match Scores (Strict)")
    print("-----------------------------------------------------------------")
    print(f"Correct: {exactcorrect} Incorrect: {exactincorrect} Partial: {exactpartial} Missed: {exactmissed}")
    print(f"Spurious: {exactspurious} Possible: {exactpossible} Actual: {exactactual}")
    print(f"Precision: {exactprecision:.4f} Recall: {exactrecall:.4f}")
    print(f"F1: {exactf1:.4f}")
    print("-----------------------------------------------------------------")

    return selectedsemevallist, selectedsemevallistpertag, selectedalignment, selectedscores, error_analysis


def calculateExactTripleScore(reflist, candlist):
    """Calculate exact triple-level scores"""
    newreflist = [[string.lower() for string in sublist] for sublist in reflist]
    newcandlist = [[string.lower() for string in sublist] for sublist in candlist]

    allclasses = newcandlist + newreflist
    allclasses = [item for items in allclasses for item in items]
    allclasses = list(set(allclasses))

    lb = preprocessing.MultiLabelBinarizer(classes=allclasses)
    mcbin = lb.fit_transform(newcandlist)
    mrbin = lb.fit_transform(newreflist)

    precision = precision_score(mrbin, mcbin, average="macro")
    recall = recall_score(mrbin, mcbin, average="macro")
    f1 = f1_score(mrbin, mcbin, average="macro")

    print("Full Triple Scores")
    print("-----------------------------------------------------------------")
    print(f"Precision: {precision:.4f} Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")


def save_error_analysis(error_analysis, output_dir):
    """Save error analysis results to files (JSON & text)"""
    os.makedirs(output_dir, exist_ok=True)

    # Save complete JSON report
    json_path = os.path.join(output_dir, "error_analysis.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(error_analysis, f, ensure_ascii=False, indent=2)

    # Save readable text report
    txt_path = os.path.join(output_dir, "error_report.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Knowledge Graph Extraction Evaluation - Error Analysis Report\n")
        f.write("=" * 80 + "\n\n")

        # Statistics
        f.write("[Summary Statistics]\n")
        f.write("-" * 40 + "\n")
        f.write(f"Correct triplets: {len(error_analysis['correct_triplets'])}\n")
        f.write(f"Incorrect triplets: {len(error_analysis['incorrect_triplets'])}\n")
        f.write(f"Missed triplets: {len(error_analysis['missed_triplets'])}\n")
        f.write(f"Spurious triplets: {len(error_analysis['spurious_triplets'])}\n")
        f.write(f"Entries with issues: {len(error_analysis['details_per_entry'])}\n")
        f.write("\n")

        # Missed triplets
        f.write("[Missed Triplets] (in gold but not in predictions)\n")
        f.write("-" * 40 + "\n")
        if error_analysis['missed_triplets']:
            for item in error_analysis['missed_triplets']:
                f.write(f"  Entry #{item['entry_idx']}: {item['triplet']}\n")
        else:
            f.write("  None\n")
        f.write("\n")

        # Spurious triplets
        f.write("[Spurious Triplets] (in predictions but not in gold)\n")
        f.write("-" * 40 + "\n")
        if error_analysis['spurious_triplets']:
            for item in error_analysis['spurious_triplets']:
                f.write(f"  Entry #{item['entry_idx']}: {item['triplet']}\n")
        else:
            f.write("  None\n")
        f.write("\n")

        # Incorrect triplets
        f.write("[Partially Correct Triplets] (matched but not exact)\n")
        f.write("-" * 40 + "\n")
        if error_analysis['incorrect_triplets']:
            for item in error_analysis['incorrect_triplets']:
                f.write(f"  Entry #{item['entry_idx']}:\n")
                f.write(f"    Gold: {item['gold']}\n")
                f.write(f"    Pred: {item['pred']}\n")
                f.write(f"    Strict F1: {item['strict_f1']:.4f}\n")
                f.write("\n")
        else:
            f.write("  None\n")
        f.write("\n")

    print(f"\nError analysis report saved to:")
    print(f"  - JSON: {json_path}")
    print(f"  - Text: {txt_path}")

    return json_path, txt_path


def print_error_summary(error_analysis, top_k=20, print_all=False):
    """Print error summary to console"""
    print("\n" + "=" * 60)
    print("Error Analysis Summary")
    print("=" * 60)
    
    # Count by type
    print(f"\nCorrect: {len(error_analysis['correct_triplets'])}")
    print(f"Incorrect: {len(error_analysis['incorrect_triplets'])}")
    print(f"Missed: {len(error_analysis['missed_triplets'])}")
    print(f"Spurious: {len(error_analysis['spurious_triplets'])}")


def save_error_csv(error_analysis, output_dir):
    """Save error details to CSV files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Missed triplets CSV
    missed_path = os.path.join(output_dir, "missed_triplets.csv")
    with open(missed_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['entry_idx', 'triplet'])
        for item in error_analysis['missed_triplets']:
            writer.writerow([item['entry_idx'], item['triplet']])
    
    # Spurious triplets CSV
    spurious_path = os.path.join(output_dir, "spurious_triplets.csv")
    with open(spurious_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['entry_idx', 'triplet'])
        for item in error_analysis['spurious_triplets']:
            writer.writerow([item['entry_idx'], item['triplet']])
    
    # Incorrect triplets CSV
    incorrect_path = os.path.join(output_dir, "incorrect_triplets.csv")
    with open(incorrect_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['entry_idx', 'gold', 'pred', 'f1'])
        for item in error_analysis['incorrect_triplets']:
            writer.writerow([item['entry_idx'], item['gold'], item['pred'], item['strict_f1']])


def main(reffile, candfile, output_dir="./error_analysis",
         print_top: int = 20, print_all: bool = False, csv_output: Optional[str] = None):
    """Main evaluation function"""
    print("=" * 60)
    print("Starting Knowledge Graph Extraction Evaluation...")
    print("=" * 60)

    reflist, newreflist = getRefs(reffile)
    candlist, newcandlist = getCands(candfile)

    # Save original lists for error analysis
    original_reflist = [r.copy() for r in reflist]
    original_candlist = [c.copy() for c in candlist]

    totalsemevallist, totalsemevallistpertag = calculateAllScores(newreflist, newcandlist)

    # Calculate system scores + collect errors
    result = calculateSystemScore(
        totalsemevallist,
        totalsemevallistpertag,
        newreflist,
        newcandlist,
        original_reflist,
        original_candlist
    )
    selectedsemevallist, selectedsemevallistpertag, selectedalignment, selectedscores, error_analysis = result

    calculateExactTripleScore(reflist, candlist)

    # Save error analysis (JSON/TXT)
    save_error_analysis(error_analysis, output_dir)

    # Console summary + CSV export
    print_error_summary(error_analysis, top_k=print_top, print_all=print_all)
    csv_dir = csv_output if csv_output is not None else output_dir
    save_error_csv(error_analysis, csv_dir)
    print(f"CSV details exported to: {csv_dir}")

    return error_analysis


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--edc_output", required=True, help="Prediction file path")
    parser.add_argument("--reference", required=True, help="Gold reference file path")
    parser.add_argument("--max_length_diff", default=None, help="Max length difference threshold")
    parser.add_argument("--error_output", default="./error_analysis", help="Error analysis output directory")
    parser.add_argument("--print_top", type=int, default=20, help="Max items to print per category")
    parser.add_argument("--print_all", action="store_true", help="Print all errors")
    parser.add_argument("--csv_output", default=None, help="CSV output directory")
    args = parser.parse_args()

    result_xml_path, gold_xml_path = convert_to_xml(args.edc_output, args.reference, args.max_length_diff)
    main(gold_xml_path, result_xml_path,
         output_dir=args.error_output,
         print_top=args.print_top,
         print_all=args.print_all,
         csv_output=args.csv_output)
