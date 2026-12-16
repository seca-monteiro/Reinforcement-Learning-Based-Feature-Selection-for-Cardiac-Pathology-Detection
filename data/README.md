# Data

The analysis uses records of the Caravana do Coração screening programme. They
are not distributed with the code.

`scripts/build_dataset.py` expects three Excel files:

1. **Clinical records**, with a sheet named `spss` and one row per participant.
   It must contain `id_paciente`, the predictors listed in `fselect/config.py`,
   the diagnosis (`DIAG_FINAL`) and the echocardiogram result (`eco_resultado`).
2. **Annotations of campaign CC2**, with the columns `Patient_ID` (the same as
   `id_paciente`), `Patient_ID_in_CC3` (0 when there is no link) and `DOUBTS`
   (the annotator's comment on recording quality).
3. **Annotations of campaign CC3**, with the columns `Patient` and `DOUBTS`.

The comments are converted into `CLEAN`, `DOUBTS` or `TRASH`. Participants
without annotated recordings are marked `NONE` and kept in the analysis.

Heart sound recordings from the same programme are publicly available in the
[CirCor DigiScope dataset](https://physionet.org/content/circor-heart-sound/).
This project does not use them.
