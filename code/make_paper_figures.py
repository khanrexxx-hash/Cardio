"""Paper figures not produced by run_q1.py (convergence, forest plot, subgroups, correlation).
Usage: python make_paper_figures.py results results/figures heart_disease_health_indicators_BRFSS2015.csv"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys
R=sys.argv[1] if len(sys.argv)>1 else 'results'; F=sys.argv[2] if len(sys.argv)>2 else 'results/figures'
DATA=sys.argv[3] if len(sys.argv)>3 else 'heart_disease_health_indicators_BRFSS2015.csv'
def save(n): plt.tight_layout(); plt.savefig(f'{F}/{n}.png',dpi=300); plt.savefig(f'{F}/{n}.pdf'); plt.close()
order=["Logistic Regression (CW)","Standard LightGBM","Cost-Sensitive LightGBM","Tuned Cost-Sensitive LightGBM","Cost-Sensitive XGBoost",
 "Cost-Sensitive CatBoost","Cost-Sensitive Random Forest","Balanced Random Forest","Cost-Sensitive SVM","SMOTE + LightGBM",
 "Heterogeneous Ensemble (simple)","Heterogeneous Ensemble (weighted)"]
m=pd.read_csv(f'{R}/table_main_results.csv')
d=m[m.operating_point=='default 0.5'].set_index('model').loc[order]; o=m[m.operating_point!='default 0.5'].set_index('model').loc[order]
# convergence
y=np.arange(len(order)); plt.figure(figsize=(7,5))
plt.barh(y+0.2,d.cost,0.4,color='#bbbbbb',label='Default threshold (0.5)')
plt.barh(y-0.2,o.cost,0.4,color='#1f77b4',label='Cost-optimal threshold (selected on validation)')
plt.yticks(y,order,fontsize=8); plt.gca().invert_yaxis(); plt.xlabel('Total misclassification cost on test set (5·FN + FP)')
plt.xlim(14000,23000); plt.legend(fontsize=8,loc='upper center',bbox_to_anchor=(0.35,-0.12),ncol=1,frameon=False); save('convergence_cost')
# forest
c=pd.read_csv(f'{R}/table_bootstrap_ci.csv').set_index('model').loc[order]
plt.figure(figsize=(6.5,4.8))
plt.errorbar(o.cost,y,xerr=[o.cost-c.cost_lo,c.cost_hi-o.cost],fmt='o',color='k',ecolor='#1f77b4',capsize=3)
plt.axvline(o.cost.min(),ls=':',color='grey'); plt.yticks(y,order,fontsize=8); plt.gca().invert_yaxis()
plt.xlabel('Test-set cost at cost-optimal threshold (95% bootstrap CI)'); save('forest_cost')
# subgroups
s=pd.read_csv(f'{R}/table_subgroups.csv'); s=s[s.model=='Heterogeneous Ensemble (simple)']
lv=[('Sex','Female'),('Sex','Male'),('Age group','18-39'),('Age group','40-59'),('Age group','60+'),('Income','Low (<$20k)'),('Income','Middle'),('Income','High (>=$50k)')]
rows=[s[(s.group==g)&(s.level==l)].iloc[0] for g,l in lv]; lab=[f'{g}: {l}' for g,l in lv]
x=np.arange(len(rows)); plt.figure(figsize=(7.5,4.2))
plt.bar(x-0.2,[r.recall for r in rows],0.4,label='Recall (sensitivity)',color='#d62728')
plt.bar(x+0.2,[r.prevalence for r in rows],0.4,label='Outcome prevalence',color='#7f7f7f')
plt.xticks(x,lab,rotation=30,ha='right',fontsize=8); plt.ylabel('Proportion'); plt.legend(fontsize=8); save('subgroups')
# correlation
df=pd.read_csv(DATA)
cor=df.corr(); top=cor['HeartDiseaseorAttack'].abs().sort_values(ascending=False).index[:13]
import matplotlib.colors as mc
plt.figure(figsize=(7.5,6.3)); cm=cor.loc[top,top].values
im=plt.imshow(cm,cmap='RdBu_r',vmin=-1,vmax=1); plt.colorbar(im,fraction=0.046)
plt.xticks(range(13),top,rotation=60,ha='right',fontsize=8); plt.yticks(range(13),top,fontsize=8)
for i in range(13):
    for j in range(13): plt.text(j,i,f'{cm[i,j]:.2f}',ha='center',va='center',fontsize=5.5,color='white' if abs(cm[i,j])>0.5 else 'black')
save('correlation')
print(cor['HeartDiseaseorAttack'].drop('HeartDiseaseorAttack').sort_values().round(3).to_string())
off=cor.loc[top,top].where(~np.eye(13,dtype=bool)).abs().max().max(); print('max offdiag among top', off)
offall=cor.drop('HeartDiseaseorAttack').drop(columns='HeartDiseaseorAttack').where(~np.eye(21,dtype=bool)).abs().max().max(); print('max all',offall)
