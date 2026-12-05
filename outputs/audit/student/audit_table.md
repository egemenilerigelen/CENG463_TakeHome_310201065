| Column | Type | Availability | Use | Unique | Min | Max | Zeros | Missing | Codes (doc/present/undoc/rare<10) |
|---|---|---|---|---|---|---|---|---|---|
| Marital status | nominal | enrollment | main | 6 | 1 | 6 | 0 | 0 | 6/6/0/2 |
| Application mode | nominal | enrollment | main | 18 | 1 | 57 | 0 | 0 | 18/18/0/4 |
| Application order | ordinal | enrollment | main | 8 | 0 | 9 | 1 | 0 |  |
| Course | nominal | enrollment | main | 17 | 33 | 9991 | 0 | 0 | 17/17/0/0 |
| Daytime/evening attendance | binary | enrollment | main | 2 | 0 | 1 | 483 | 0 | 2/2/0/0 |
| Previous qualification | nominal | enrollment | main | 17 | 1 | 43 | 0 | 0 | 17/17/0/7 |
| Previous qualification (grade) | numeric | enrollment | main | 101 | 95 | 190 | 0 | 0 |  |
| Nacionality | nominal | enrollment | main | 21 | 1 | 109 | 0 | 0 | 21/21/0/16 |
| Mother's qualification | nominal | enrollment | main | 29 | 1 | 44 | 0 | 0 | 29/29/0/19 |
| Father's qualification | nominal | enrollment | main | 34 | 1 | 44 | 0 | 0 | 34/34/0/22 |
| Mother's occupation | nominal | enrollment | main | 32 | 0 | 194 | 144 | 0 | 32/32/0/18 |
| Father's occupation | nominal | enrollment | main | 46 | 0 | 195 | 128 | 0 | 46/46/0/32 |
| Admission grade | numeric | enrollment | main | 620 | 95 | 190 | 0 | 0 |  |
| Displaced | binary | enrollment | main | 2 | 0 | 1 | 1998 | 0 | 2/2/0/0 |
| Educational special needs | binary | enrollment | main | 2 | 0 | 1 | 4373 | 0 | 2/2/0/0 |
| Debtor | binary | ambiguous | sensitivity_only | 2 | 0 | 1 | 3921 | 0 | 2/2/0/0 |
| Tuition fees up to date | binary | ambiguous | sensitivity_only | 2 | 0 | 1 | 528 | 0 | 2/2/0/0 |
| Gender | binary | enrollment | main | 2 | 0 | 1 | 2868 | 0 | 2/2/0/0 |
| Scholarship holder | binary | ambiguous | sensitivity_only | 2 | 0 | 1 | 3325 | 0 | 2/2/0/0 |
| Age at enrollment | numeric | enrollment | main | 46 | 17 | 70 | 0 | 0 |  |
| International | binary | enrollment | main | 2 | 0 | 1 | 4314 | 0 | 2/2/0/0 |
| Curricular units 1st sem (credited) | numeric | sem1_end | main | 21 | 0 | 20 | 3847 | 0 |  |
| Curricular units 1st sem (enrolled) | numeric | sem1_end | main | 23 | 0 | 26 | 180 | 0 |  |
| Curricular units 1st sem (evaluations) | numeric | sem1_end | main | 35 | 0 | 45 | 349 | 0 |  |
| Curricular units 1st sem (approved) | numeric | sem1_end | main | 23 | 0 | 26 | 718 | 0 |  |
| Curricular units 1st sem (grade) | numeric | sem1_end | main | 805 | 0 | 18.875 | 718 | 0 |  |
| Curricular units 1st sem (without evaluations) | numeric | sem1_end | main | 11 | 0 | 12 | 4130 | 0 |  |
| Curricular units 2nd sem (credited) | numeric | sem2_end | leakage_demo_only | 19 | 0 | 19 | 3894 | 0 |  |
| Curricular units 2nd sem (enrolled) | numeric | sem2_end | leakage_demo_only | 22 | 0 | 23 | 180 | 0 |  |
| Curricular units 2nd sem (evaluations) | numeric | sem2_end | leakage_demo_only | 30 | 0 | 33 | 401 | 0 |  |
| Curricular units 2nd sem (approved) | numeric | sem2_end | leakage_demo_only | 20 | 0 | 20 | 870 | 0 |  |
| Curricular units 2nd sem (grade) | numeric | sem2_end | leakage_demo_only | 786 | 0 | 18.5714 | 870 | 0 |  |
| Curricular units 2nd sem (without evaluations) | numeric | sem2_end | leakage_demo_only | 10 | 0 | 12 | 4142 | 0 |  |
| Unemployment rate | numeric | ambiguous | sensitivity_only | 10 | 7.6 | 16.2 | 0 | 0 |  |
| Inflation rate | numeric | ambiguous | sensitivity_only | 9 | -0.8 | 3.7 | 0 | 0 |  |
| GDP | numeric | ambiguous | sensitivity_only | 10 | -4.06 | 3.51 | 0 | 0 |  |
