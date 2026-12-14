"""Long user-interface texts (English); Chinese in zh_texts.py."""

STAGE_TEXT = {
    "1967": "Muchi (1967), Trans. ISIJ 7:223. Steady 1D counter-current model from the stock line to the tuyere "
            "level: indirect reduction by CO and H2 (unreacted-core model), solution loss, direct reduction of "
            "molten wustite, limestone decomposition, coke + H2O; water-gas shift at equilibrium; rates at 1 atm; "
            "linear specific heat of the solids. The production rate is the plant value.",
    "1970a": "Yagi & Muchi (1970a), Trans. ISIJ 10:181, 'improved model': + silica reduction in slag (silicon in "
             "pig iron), water-gas shift as a rate (furnace A), specific heat of the solids from their "
             "components, choice of the heat-transfer correlation (Ranz, single particle Eq. 12 / packed bed "
             "Eq. 13). Furnace A at the top pressure of Table 2 (2.033e4 kg/m²).",
    "1970b": "Yagi & Muchi (1970b), Trans. ISIJ 10:392: + effect of gas pressure on the rates, ore diameter in "
             "the ore reactions, k1 = exp(6.3586 - 6877.8/RT) (Eq. 32), k2 = 2.99e13 exp(-80000/RT) (Eq. 4). Productivity "
             "mode: the production rate W_p and the carbon ratio C_r are computed so that the ore is reduced at "
             "the tuyere level and the coke balance closes.",
}
MODES = ["Plant production rate (as charged)", "Productivity (W_p and C_r computed)"]


ABOUT = ("BF Kinetic Model\n\nOne steady one-dimensional kinetic model of the iron blast furnace, rebuilt in "
         "three stages from:\n"
         "  Muchi, I. (1967) Mathematical model of blast furnace. Trans. ISIJ 7, 223-237.\n"
         "  Yagi, J., Muchi, I. (1970a) Improved mathematical model for estimating process variables in blast "
         "furnace. Trans. ISIJ 10, 181-187.\n"
         "  Yagi, J., Muchi, I. (1970b) Theoretical estimations on the longitudinal distributions of process "
         "variables in blast furnace and on its productivity. Trans. ISIJ 10, 392-405.\n\n"
         "Course project, Ferrous Metallurgy (I), USTB. See README.md and DATA_SOURCES.md.")



STUDY_NOTE = ("The other conditions are the standard operation of Yagi & Muchi (1970b): P0 = 2.033e4 kg/m², "
              "Fb = 2942.2 Nm³/min, Tb = 1366 K, steam 23.2 g/Nm³, dp1 = 19.35 mm. Each point is a productivity "
              "calculation (about 30-60 s).")

NOTE_2D = ("Burden layers: Kuwabara & Muchi (1977), V-shaped layers with apparent angles of repose, resolved layer by "
           "layer on a fine grid. Voidage: Yagi (1982) Eqs. 21-22. Gas flow: vector Ergun equation (Yagi 1982) through "
           "the individual layers, coupled with the rings. Reactions and balances: the 1D model of the three papers in "
           "every ring. Stored runs (Tb = 1266, 1366, 1466 K, 6 rings) are shown at once; other inputs are computed "
           "(about 3 minutes).")

NOTE_AI = ("AI surrogate: Gaussian-process regression trained on runs of the 2D model (inputs: ore angle of repose, blast "
           "temperature, blast volume, O2 enrichment; Latin-hypercube design). It answers at once but only reproduces the "
           "2D model inside the training ranges; the table gives its error on runs that were not used for training.")
