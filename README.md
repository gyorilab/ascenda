# ASCENDA

**A**ttention over **S**emantics for **C**ollective **EN**tity **D**is**A**mbiguation

ASCENDA re-ranks the candidates returned by [Gilda](https://github.com/gyorilab/gilda)
for biomedical entity mentions by disambiguating all mentions from one source
(a document, table, or dataset) jointly, so that each mention can use the others as
context. This helps most in cases where no surrounding text is present to help disambiguate 
ambiguous mentions, such as a field of entity names in a dataset.

## How it works
Broadly, ASCENDA works as follows:
1. Gilda retrieves a ranked candidate list for each mention.
2. A frozen PubMedBERT encoder embeds every mention and candidate.
3. Three rounds of self-attention let mentions from one source update
   their beliefs over their candidates.
4. Each mention's candidates are returned in a potentially new order.

## Installation
```bash
git lfs install
git clone https://github.com/gyorilab/ascenda.git
cd ascenda
pip install -e .
```

The pre-trained model checkpoint and caches are stored in this repository with Git LFS. 

ASCENDA also requires Python 3.10 or later.

## Usage
The toy example below illustrates how ASCENDA can be used in practice. 

```python
import gilda
import ascenda

mentions = ["ER", "tamoxifen", "breast cancer"]
candidates = {m: gilda.ground(m) for m in mentions}

reranked = ascenda.disambiguate(candidates)
for mention, matches in reranked.items():
    if matches:
        top = matches[0].term
        print(mention, f"{top.db}:{top.id}", top.entry_name)
```

Mentions passed in one call to ASCENDA must come from the same source.

## Demo

The notebook `ascenda/jd_model_demo.ipynb` walks through the model and compares it with
Gilda on held-out sources from BioID, BC5CDR, NLM-Chem, NCBI Disease,
GNormPlus, and MedMentions.

## License

BSD 2-Clause. See `LICENSE`.
