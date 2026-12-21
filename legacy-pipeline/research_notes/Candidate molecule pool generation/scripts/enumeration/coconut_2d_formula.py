import sys, pandas as pd
def main():
    df=pd.read_csv(sys.argv[1],usecols=['standard_inchi_key','exact_molecular_weight','molecular_formula','heavy_atom_count'],low_memory=False)
    df['exact_molecular_weight']=pd.to_numeric(df.exact_molecular_weight,errors='coerce')
    d=df[(df.exact_molecular_weight>=157)&(df.exact_molecular_weight<=1159)].copy()
    d['k14']=d.standard_inchi_key.astype(str).str[:14]
    print('rows 157-1159',len(d),'unique 2D first-blocks',d.k14.nunique())
    g=d.drop_duplicates('k14').groupby('molecular_formula').size().sort_values(ascending=False)
    print('unique formulas',g.shape[0],'quantiles of 2D isomers per formula', {q:float(g.quantile(q)) for q in (0.25,0.5,0.75,0.9,0.99,0.999)})
    print('top',g.head(12).to_dict())
    for f in ['C15H20O4','C20H30O3','C15H24O','C10H16O5','C12H13NO2','C9H12N2O5','C21H20O11','C27H30O16','C30H48O3','C42H68O13']:
        print(f,int(g.get(f,0)))
    # unique 2D structures per heavy-atom band
    u=d.drop_duplicates('k14')
    print('2D unique by heavy-atom band', {str(k):int(v) for k,v in pd.cut(u.heavy_atom_count,[0,13,17,20,25,30,40,60,200]).value_counts().sort_index().items()})
if __name__=='__main__':
    main()
