NOT_ENTITY = 'not-entity'
NOT_RELATION = 'not-relation'

TEMPORAL_ENTITY_TYPES = [NOT_ENTITY, 'ADMISSION', 'DISCHARGE','TREATMENT',
                          'PROBLEM',  'TEST', 'CLINICAL_DEPT',  'EVIDENTIAL',
                            'DATE', 'OCCURRENCE', 'TIME', 'DURATION', 'FREQUENCY']


TEMPORAL_RELATION_TYPES = [NOT_RELATION, "BEFORE", "AFTER", "OVERLAP"]# -1, 1, 0]

TEMPORAL = 'i2b2'
DATASETS = [TEMPORAL]


notetype2service={'General Eye Note': "Eye", 'Progress Notes':"Progress", 
                  'Nutrition Note':"Nutrition", 'Family Medicine Note':"Family Medicine", 
                  'Discharge Summary':"Discharge", 'Inpatient Progress Note':"Inpatient", 
                  'History and Physical Note':"History and Physical", 
                  'Emergency Department Note':"Emergency", 
                  'Endocrinology Note': "Endocrinology",
                  "Specialty Pharmacy Services": "Specialty Pharmacy",
                  "Diet Instructions":"Diet Instructions", "ED Notes":"Emergency",
                  "Outpatient Pharmacy Note":"Outpatient Pharmacy", "Discharge Note":"Discharge",
                  "Dialysis Rounding":"Dialysis Rounding", "Diabetes Education":"Diabetes Education"
                  } 

