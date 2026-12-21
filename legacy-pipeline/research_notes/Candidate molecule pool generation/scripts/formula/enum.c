// Own enumeration code (not downloaded). Usage: ./enum queries.txt outdir
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>
static const double mC=12.0,mH=1.00782503207,mN=14.0030740048,mO=15.99491461956,mP=30.97376163,mS=31.972071,mF=18.99840322,mCl=34.96885268,mBr=78.9183371,mI=126.904473;
#define NSTAGE 7
#define NPPM 4
static const double PPM[NPPM]={5.0,3.0,2.0,1.0};
typedef struct { int c,h,n,o,p,s,f,cl,br,i; } Fm;
static inline int64_t packf(const Fm*a){ return (int64_t)a->c | ((int64_t)a->h<<8) | ((int64_t)a->n<<17) | ((int64_t)a->o<<24) | ((int64_t)a->p<<31) | ((int64_t)a->s<<36) | ((int64_t)a->f<<41) | ((int64_t)a->cl<<47) | ((int64_t)a->br<<52) | ((int64_t)a->i<<56); }
// Kind & Fiehn 2007 Table 1: rule 1 (higher of DNP/Wiley) per mass band; iodine absent from their table -> cap 8
static void rule1caps(double M,int*cm,int*hm,int*nm,int*om,int*pm,int*sm,int*fm,int*clm,int*brm,int*im){
 if(M<500){*cm=39;*hm=72;*nm=20;*om=20;*pm=9;*sm=10;*fm=16;*clm=10;*brm=5;*im=8;}
 else if(M<1000){*cm=78;*hm=126;*nm=25;*om=27;*pm=9;*sm=14;*fm=34;*clm=12;*brm=8;*im=8;}
 else {*cm=156;*hm=236;*nm=32;*om=63;*pm=9;*sm=14;*fm=48;*clm=12;*brm=10;*im=8;}
}
static inline int stages(const Fm*a,double M){
 int cm,hm,nm,om,pm,sm,fm,clm,brm,im; rule1caps(M,&cm,&hm,&nm,&om,&pm,&sm,&fm,&clm,&brm,&im);
 int st=0; // stage0 passes always
 if(a->c>cm||a->h>hm||a->n>nm||a->o>om||a->p>pm||a->s>sm||a->f>fm||a->cl>clm||a->br>brm||a->i>im) return 0;
 st=1;
 long V=4*a->c + a->h + 3*a->n + 2*a->o + 5*a->p + 6*a->s + a->f + a->cl + a->br + a->i;
 int natoms=a->c+a->h+a->n+a->o+a->p+a->s+a->f+a->cl+a->br+a->i;
 int maxv=0; if(a->c)maxv=4; if(a->n&&maxv<3)maxv=3; if(a->p)maxv=5; if(a->s)maxv=6; if(a->o&&maxv<2)maxv=2; if(a->h&&maxv<1)maxv=1; if((a->f||a->cl||a->br||a->i)&&maxv<1)maxv=1;
 // Lewis/SENIOR: V even; V>=2*maxv; V>=2*(natoms-1)
 if(V&1) return st; if(V<2*maxv) return st; if(V<2*(natoms-1)) return st;
 st=2; if(a->c==0) return st;
 double hc=(double)a->h/a->c; if(hc<0.2||hc>3.1) return st; st=3;
 double c=a->c;
 if(a->n/c>1.3||a->o/c>1.2||a->p/c>0.3||a->s/c>0.8||a->f/c>1.5||a->cl/c>0.8||a->br/c>0.8) return st; st=4;
 // rule 6 (Table 3)
 int N=a->n,O=a->o,P=a->p,S=a->s;
 if(N>1&&O>1&&P>1&&S>1 && !(N<10&&O<20&&P<4&&S<3)) return st;
 if(N>3&&O>3&&P>3 && !(N<11&&O<22&&P<6)) return st;
 if(O>1&&P>1&&S>1 && !(O<14&&P<3&&S<3)) return st;
 if(P>1&&S>1&&N>1 && !(P<3&&S<3&&N<4)) return st;
 if(N>6&&O>6&&S>6 && !(N<19&&O<14&&S<8)) return st;
 st=5;
 // RDBE >=0 integer (lowest valences)
 double rdbe=a->c-(a->h+a->f+a->cl+a->br+a->i)/2.0+(a->n+a->p)/2.0+1.0;
 if(rdbe<0) return st; st=6; return st;
}
typedef struct { double M; int band; } Q;
int main(int argc,char**argv){
 FILE*fi=fopen(argv[1],"r"); Q*q=malloc(sizeof(Q)*1000000); int nq=0; double m; int b;
 while(fscanf(fi,"%lf %d",&m,&b)==2){q[nq].M=m;q[nq].band=b;nq++;} fclose(fi);
 long results_n=0; char path[4096];
 snprintf(path,sizeof path,"%s/enum_results.tsv",argv[2]); FILE*fo=fopen(path,"w");
 fprintf(fo,"M\tband\tms");
 for(int al=0;al<2;al++) for(int s=0;s<NSTAGE;s++) for(int p=0;p<NPPM;p++) fprintf(fo,"\t%s_s%d_%g",al?"chnops":"all",s,PPM[p]);
 fprintf(fo,"\n");
 #pragma omp parallel for schedule(dynamic,1)
 for(int qi=0;qi<nq;qi++){
  double M=q[qi].M; double tol=M*PPM[0]*1e-6;
  long cnt[2][NSTAGE][NPPM]; memset(cnt,0,sizeof cnt);
  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
  int64_t *dump=NULL; long ndump=0,capdump=0;
  // loop order I,Br,Cl,S,P,F,O,N then C,H solved
  for(int I=0;I<=10 && I*mI<=M+tol;I++){ double m1=I*mI;
  for(int Br=0;Br<=10 && m1+Br*mBr<=M+tol;Br++){ double m2=m1+Br*mBr;
  for(int Cl=0;Cl<=15 && m2+Cl*mCl<=M+tol;Cl++){ double m3=m2+Cl*mCl;
  for(int S=0;S<=15 && m3+S*mS<=M+tol;S++){ double m4=m3+S*mS;
  for(int P=0;P<=10 && m4+P*mP<=M+tol;P++){ double m5=m4+P*mP;
  for(int F=0;F<=20 && m5+F*mF<=M+tol;F++){ double m6=m5+F*mF;
  for(int O=0;O<=30 && m6+O*mO<=M+tol;O++){ double m7=m6+O*mO;
  for(int N=0;N<=20 && m7+N*mN<=M+tol;N++){ double m8=m7+N*mN;
    double R=M-m8; // remaining for C and H
    if(R<-tol) continue;
    int cmax=(int)floor((R+tol)/mC); if(cmax>80) cmax=80;
    // H<=150 ==> C >= (R-tol-150*mH)/12
    int cmin=(int)ceil((R-tol-150.5*mH)/mC); if(cmin<0) cmin=0;
    for(int C=cmin;C<=cmax;C++){
      double r=R-C*mC; long h=lround(r/mH); if(h<0||h>150) continue;
      double d=fabs(r-h*mH);
      if(d>tol) continue;
      double ppm=d/M*1e6;
      Fm a={C,(int)h,N,O,P,S,F,Cl,Br,I};
      int st=stages(&a,M);
      int hal=(F+Cl+Br+I)==0;
      for(int p=0;p<NPPM;p++) if(ppm<=PPM[p]){ cnt[0][0][p]++; if(st>=1)cnt[0][1][p]++; if(st>=2)cnt[0][2][p]++; if(st>=3)cnt[0][3][p]++; if(st>=4)cnt[0][4][p]++; if(st>=5)cnt[0][5][p]++; if(st>=6)cnt[0][6][p]++;
        if(hal){ cnt[1][0][p]++; if(st>=1)cnt[1][1][p]++; if(st>=2)cnt[1][2][p]++; if(st>=3)cnt[1][3][p]++; if(st>=4)cnt[1][4][p]++; if(st>=5)cnt[1][5][p]++; if(st>=6)cnt[1][6][p]++; } }
      if(st>=6){ if(ndump==capdump){capdump=capdump?capdump*2:1024; dump=realloc(dump,capdump*sizeof(int64_t));} dump[ndump++]=packf(&a); }
    }
  }}}}}}}}
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double ms=(t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6;
  char line[8192]; int off=snprintf(line,sizeof line,"%.6f\t%d\t%.3f",M,q[qi].band,ms);
  for(int al=0;al<2;al++) for(int s=0;s<NSTAGE;s++) for(int p=0;p<NPPM;p++) off+=snprintf(line+off,sizeof line-off,"\t%ld",cnt[al][s][p]);
  #pragma omp critical
  { fprintf(fo,"%s\n",line); results_n++; }
  snprintf(path,sizeof path,"%s/dump_%06d.bin",argv[2],qi);
  FILE*fd=fopen(path,"wb"); fwrite(&M,sizeof(double),1,fd); fwrite(dump,sizeof(int64_t),ndump,fd); fclose(fd); free(dump);
 }
 fclose(fo); printf("done %d queries\n",nq); return 0; }
