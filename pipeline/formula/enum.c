/* Count molecular formulas within a ppm window of a neutral mass, under per-band
   "generous" bounds (COCONUT q99.99) from the research report.
   Modes:  window <mass> <ppm> <elemset>      -> count formulas in that window
           total  <lo> <hi>  <elemset>        -> count all formulas with mass in [lo,hi)
   elemset: 10 = C,H,N,O,P,S,F,Cl,Br,I ; 6 = CHNOPS only
   Bounds are selected by the band of the *target* mass (window) or of each formula (total). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static const double mC=12.0, mH=1.00782503207, mN=14.0030740048, mO=15.9949146196,
  mP=30.97376163, mS=31.97207100, mF=18.99840322, mCl=34.96885268, mBr=78.9183371, mI=126.904473;

typedef struct { int C,H,N,O,P,S,F,Cl,Br,I,minC,rdbeMax;
                 double hcLo,hcHi,nc,oc,pc,sc,xc; } B;

/* generous bounds per mass band */
static B band_for(double m){
  B b;
  if(m<300){ b=(B){22,44,8,10,2,6, 6,5,3,1, 1,16, 0.0,4.0, 1.34,3.34,1.0,2.0,2.0}; }
  else if(m<500){ b=(B){35,70,9,15,3,5, 6,7,4,2, 3,24, 0.26,2.5, 0.73,2.17,0.34,0.45,1.0}; }
  else if(m<800){ b=(B){56,106,13,24,4,6, 6,6,6,3, 6,34, 0.2,2.36, 0.6,2.0,0.4,0.27,1.14}; }
  else { b=(B){79,152,19,36,6,7, 6,6,7,4, 15,44, 0.38,2.09, 0.5,1.5,0.3,0.24,0.39}; }
  return b;
}

static long long count=0;
static double LO,HI; static int NEL;

/* check ratio/RDBE/parity bounds for a complete formula under band b */
static inline int ok(int C,int H,int N,int O,int P,int S,int F,int Cl,int Br,int I,const B*b){
  int X=F+Cl+Br+I;
  if(C<b->minC||C>b->C) return 0;
  if(H>b->H||N>b->N||O>b->O||P>b->P||S>b->S) return 0;
  if(F>b->F||Cl>b->Cl||Br>b->Br||I>b->I) return 0;
  if(((H+X+N+P)&1)) return 0;                 /* even-electron / LEWIS */
  double rd = C - (H+X)/2.0 + (N+P)/2.0 + 1.0; /* RDBE */
  if(rd<0||rd>b->rdbeMax) return 0;
  if(fabs(rd-floor(rd+0.5))>1e-9) return 0;
  double c=(double)C;
  double hc=H/c; if(hc<b->hcLo-1e-12||hc>b->hcHi+1e-12) return 0;
  if(N/c>b->nc+1e-12) return 0;
  if(O/c>b->oc+1e-12) return 0;
  if(P/c>b->pc+1e-12) return 0;
  if(S/c>b->sc+1e-12) return 0;
  if(X/c>b->xc+1e-12) return 0;
  return 1;
}

int main(int argc,char**argv){
  if(argc<5){fprintf(stderr,"usage: mode a b elemset\n");return 1;}
  int total = strcmp(argv[1],"total")==0;
  double a=atof(argv[2]), bb=atof(argv[3]); NEL=atoi(argv[4]);
  if(total){ LO=a; HI=bb; } else { double ppm=bb; LO=a*(1-ppm*1e-6); HI=a*(1+ppm*1e-6); }
  /* widest bounds across bands bound the loops; per-formula band check happens in ok() */
  B W = band_for(total? (HI-1e-9) : a);
  if(total){ /* widest limits across all four bands */
    W.C=79;W.H=152;W.N=19;W.O=36;W.P=6;W.S=7;W.F=6;W.Cl=7;W.Br=7;W.I=4;W.minC=1;W.rdbeMax=44; }
  int maxF = (NEL==10)?W.F:0, maxCl=(NEL==10)?W.Cl:0, maxBr=(NEL==10)?W.Br:0, maxI=(NEL==10)?W.I:0;
  for(int I=0;I<=maxI;I++){ double m1=I*mI; if(m1>HI) break;
  for(int Br=0;Br<=maxBr;Br++){ double m2=m1+Br*mBr; if(m2>HI) break;
  for(int Cl=0;Cl<=maxCl;Cl++){ double m3=m2+Cl*mCl; if(m3>HI) break;
  for(int F=0;F<=maxF;F++){ double m4=m3+F*mF; if(m4>HI) break;
  for(int S=0;S<=W.S;S++){ double m5=m4+S*mS; if(m5>HI) break;
  for(int P=0;P<=W.P;P++){ double m6=m5+P*mP; if(m6>HI) break;
  for(int O=0;O<=W.O;O++){ double m7=m6+O*mO; if(m7>HI) break;
  for(int N=0;N<=W.N;N++){ double m8=m7+N*mN; if(m8>HI) break;
  for(int C=0;C<=W.C;C++){ double m9=m8+C*mC; if(m9>HI) break;
      /* H range so that total mass lands in [LO,HI) */
      double need_lo = LO-m9, need_hi = HI-m9;
      int h0 = (int)ceil(need_lo/mH - 1e-9); if(h0<0) h0=0;
      int h1 = (int)floor(need_hi/mH + 1e-9);
      if(h1>W.H) h1=W.H;
      for(int H=h0;H<=h1;H++){
        double m = m9 + H*mH;
        if(m<LO||m>=HI) continue;
        const B bn = total? band_for(m) : W;
        if(ok(C,H,N,O,P,S,F,Cl,Br,I,&bn)) count++;
      }
  }}}}}}}}}
  printf("%lld\n",count);
  return 0;
}
