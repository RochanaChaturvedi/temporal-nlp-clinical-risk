import pandas as pd
from datetime import datetime
import gc, re

NNOTES = 10

notetype2service={'General Eye Note': "Eye", 'Progress Notes':"Progress", 
                    'Nutrition Note':"Nutrition", 'Family Medicine Note':"Family Medicine", 
                    'Discharge Summary':"Discharge", 'Inpatient Progress Note':"Inpatient", 
                    'History and Physical Note':"History and Physical", 
                    'Emergency Department Note':"Emergency", 'Endocrinology Note':'Endocrinology', 
                    'Outpatient Pharmacy Note':'Outpatient Pharmacy', 'Discharge Note':'Discharge',
                    'Diet Instructions':'Dietitian', 'Specialty Pharmacy Services':'Specialty Pharmacy',
                    'Diabetes Education':'Diabetes Education', 'ED Notes': 'Emergency', 'Dialysis Rounding':'Nephrology'}
  
def prepare_input(row): 
    texts = []
    for date, notetype, notetext in zip(row['NOTE_DATE'], row['NOTE_TYPE'], row['NOTE_TEXT']):
        # dct = date.split("-")
        # dct = datetime(int(dct[0]), int(dct[1]), int(dct[2]))#2018-04-29
        notetext = notetext.replace("\n", " ")
        notetext = re.sub(r' {2,}' , ' ', notetext)
        notetext = notetext.strip()
        text = "Note Date : " + date + "\n" + notetype2service[notetype] + " note\n " + notetext
        texts.append(text)
    return texts      

def prepare_demhead(row):
    race= " black" if row["RACE"]=="B" else " white" if row["RACE"]=="W" else ""
    ethnicity = " hispanic" if row["ETHNICITY"]=="Y" else ""
    gender = " male" if row["GENDER"]=="M" else " female"
    age = f'{row["AGE_AT_END"]} y.o.'
    header = f'Patient is {age}{race}{ethnicity}{gender}.'
    return header

def calculate_month_difference(start, end):
    return (end.year - start.year) * 12 + (end.month - start.month)

if __name__ == "__main__":
    gc.collect()        
    print("Reading the data...")
    df = pd.read_csv(f"../../data/final_data_splits/final_llama_filtered.csv")
    for split in ['val', 'matched_test', 'train_undersampled']:
        test_df= pd.read_csv(f"../../data/final_data_splits/{split}.csv")
        data = df[df.PATIENT_ID.isin(test_df.PATIENT_ID)]
        data.loc[:, 'NOTE_DATE'] = pd.to_datetime(data['NOTE_DATE'], errors='coerce').dt.date
        data.loc[:, 'NOTE_DATE'] = data['NOTE_DATE'].apply(lambda x: x.strftime("%Y-%m-%d"))
        data = data.sort_values('NOTE_DATE')
        data = data.drop_duplicates(subset=['PATIENT_ID', 'NOTE_TEXT'], keep='first')
        dic = {'PATIENT_ID':'first', 'NOTE_DATE':list, 'NOTE_TYPE':list,
                'NOTE_TEXT':list, 'EARLIEST_DX_DATE':min, 
                'GENDER':'first', 'RACE':'first', 'ETHNICITY':'first', 'AGE_AT_END':'first','AGE_GROUP':'first' ,
                'AIM_GROUP':'first'}
        ex = data.groupby(['PATIENT_ID']).agg(dic)
        ex['NOTE_DATE'] = ex['NOTE_DATE'].apply(lambda x: x[-NNOTES:])
        ex['NOTE_TYPE'] = ex['NOTE_TYPE'].apply(lambda x: x[-NNOTES:])
        ex['NOTE_TEXT'] = ex['NOTE_TEXT'].apply(lambda x: x[-NNOTES:])
        ex['dem_text'] = ex.apply(prepare_demhead, axis=1)
        ex['input'] = ex.apply(prepare_input, axis=1)
        ex[['PATIENT_ID', 'NOTE_DATE', 'NOTE_TYPE','EARLIEST_DX_DATE',
            'GENDER', 'RACE', 'ETHNICITY', 'AGE_AT_END', 'AGE_GROUP', 'AIM_GROUP',
            'input', 'dem_text']].to_csv(f"./data/{split}.csv")
# ex.NOTE_DATE = ex.NOTE_DATE.apply(eval)
# ex.loc[:,"LAST_BEFORE_DX"]= ex.NOTE_DATE.apply(lambda x:x[-1])
# ex.loc[:,"LAST_BEFORE_DX"]= pd.to_datetime(ex.LAST_BEFORE_DX, errors= 'coerce').dt.date
# ex.loc[:,"LAST_BEFORE_DX"]= ex['LAST_BEFORE_DX'].apply(lambda x: x.strftime("%Y-%m-%d"))
# ex.loc[ex.AIM_GROUP==1, 'DAYS2DX'] = (ex.loc[ex.AIM_GROUP==1,'EARLIEST_DX_DATE']-df.loc[ex.AIM_GROUP==1,'LAST_BEFORE_DX'])
# ex.months2dx = -1
# ex.loc[ex.AIM_GROUP==1, 'months2dx'] = ex[ex.AIM_GROUP==1].apply(lambda row: calculate_month_difference(row['LAST_BEFORE_DX'], row['EARLIEST_DX_DATE']), axis=1)