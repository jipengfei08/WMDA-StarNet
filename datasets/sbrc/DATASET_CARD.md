# SBRC Dataset Card

## Dataset summary

The Student Behavior in Real-Class (SBRC) dataset is a self-collected image
classification dataset for recognizing student behavior in real university
classrooms. It contains 4,858 JPEG images from six behavior classes.

| Class | Images |
|---|---:|
| Listening | 1,107 |
| Lowering Head | 2,232 |
| Others | 618 |
| Touching Face | 395 |
| Using Phone | 159 |
| Whispering | 347 |
| **Total** | **4,858** |

The release uses `splits.csv` as the authoritative split definition:

| Split | Images |
|---|---:|
| Train | 3,886 |
| Validation | 486 |
| Test | 486 |

The split was generated once with seed 2021 and is committed so all models use
identical samples. Training code reads this file directly; it does not redraw a
split at every run.

## Directory layout

```text
datasets/sbrc/
├── Listening/
├── Lowering Head/
├── Others/
├── Touching Face/
├── Using Phone/
├── Whispering/
├── splits.csv
├── DATASET_CARD.md
└── DATA_LICENSE.md
```

## Intended use

SBRC is intended for non-commercial research and education involving classroom
behavior classification, lightweight vision models, representation learning,
and reproducibility studies. It is not intended for student identification,
biometric recognition, disciplinary decisions, grading, or other high-impact
automated decisions about individuals.

## Collection, consent, and privacy

The dataset was collected in real classroom settings with adult participants
(18–22 years old). The authors state that the public release is covered by the
applicable collection and privacy authorization. Users must nevertheless avoid
attempts to identify participants and must comply with local law and
institutional ethics requirements.

## Limitations

- The class distribution is imbalanced, especially for `Using Phone`.
- Data come from a limited set of classrooms and may not generalize to other
  institutions, age groups, camera placements, cultures, or lighting settings.
- Labels describe visible behavior, not attention, intent, learning quality, or
  any protected personal attribute.
- Model accuracy must not be interpreted as suitability for consequential
  monitoring or decision-making.

## License

The SBRC images and split manifest are released under the terms in
[`DATA_LICENSE.md`](DATA_LICENSE.md). The repository's MIT license applies to
code only.

## Citation

If you use SBRC, cite the WMDA-StarNet manuscript listed in the repository
`CITATION.cff`. Publication metadata will be updated after acceptance.
