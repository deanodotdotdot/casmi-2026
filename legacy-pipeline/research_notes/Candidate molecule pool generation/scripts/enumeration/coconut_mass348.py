import sys, pandas as pd
def main():
    df=pd.read_csv(sys.argv[1],usecols=['exact_molecular_weight','heavy_atom_count'],low_memory=False)
    df['exact_molecular_weight']=pd.to_numeric(df.exact_molecular_weight,errors='coerce')
    d=df[(df.exact_molecular_weight>=340)&(df.exact_molecular_weight<=356)]
    print('COCONUT 340-356 Da n=',len(d),'heavy atoms quantiles',d.heavy_atom_count.quantile([.05,.25,.5,.75,.95]).tolist())
if __name__=='__main__':
    main()
