# Credits

## Models

| Model | Role | Licence |
|---|---|---|
| [cidcodes/indic-e5-small](https://huggingface.co/cidcodes/indic-e5-small) | Starting weights | MIT |
| [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | The model indic-e5-small was made from | MIT |
| [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) | Teacher scores for Hindi training pairs in an earlier step | Apache 2.0 |

## Training data

None of this data is included in the release.

| Data | Used for | Licence |
|---|---|---|
| [L3Cube IndicSQuAD](https://huggingface.co/datasets/l3cube-pune/indic-squad) | Kannada, Hindi and Tamil questions and passages (machine translated) | CC BY 4.0 |
| SQuAD 1.1, Rajpurkar et al. and Wikipedia contributors | English questions and passages | CC BY-SA 4.0 |
| [Stack Overflow Python questions](https://huggingface.co/datasets/KonradSzafer/stackoverflow_python_preprocessed), Stack Overflow contributors | English technical questions | CC BY-SA 3.0 |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), 2023-11-01, Wikipedia contributors | Text in 13 Indian languages for copying the larger model | CC BY-SA 3.0 and GFDL |
| Taskmaster-2 (movies), Google LLC, Byrne et al. | English conversations | CC BY 4.0 |

The MIT licence covers the model files and code here. The datasets keep their own terms, and three are share-alike.
If your use depends on how those terms apply to trained models, please check them yourself.

## Software

This project uses the universal romanizer software 'uroman' written by Ulf Hermjakob, USC Information Sciences Institute (2015-2020).

Ulf Hermjakob, Jonathan May, and Kevin Knight. 2018. Out-of-the-box universal romanization tool uroman. In Proceedings of the 56th Annual Meeting of Association for Computational Linguistics, Demo Track.
