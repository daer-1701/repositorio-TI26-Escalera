from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
raw = root / 'data/raw/train_transaction.csv.zip'
if not raw.exists():
    raw = root.parent / raw.name
out = root / 'data/processed'
out.mkdir(parents=True, exist_ok=True)
# %%
numeric = ['TransactionAmt','dist1','C1','C2','C4','C5','C6','C7','C8','C9','C10','C11']
categories = ['ProductCD','card4','card6','addr1']
cols = numeric + categories + ['TransactionID','TransactionDT','isFraud','card1']
# Ordenar por tiempo permite reservar las operaciones más recientes para la prueba.
df = pd.read_csv(raw, usecols=cols).sort_values('TransactionDT')
print(df.shape, df.TransactionID.duplicated().sum(), df.isFraud.value_counts())
print(df.describe().T, df.isna().mean())
fig, ax = plt.subplots(1,2,figsize=(10,4))
np.log1p(df.TransactionAmt).hist(ax=ax[0],bins=45)
ax[0].set_xlabel('log(1 + monto)')
corr = df[numeric + ['isFraud']].corr()
ax[1].imshow(corr,cmap='coolwarm',vmin=-1,vmax=1)
for axis in [ax[1].set_xticks,ax[1].set_yticks]:
    axis(range(len(corr)),corr.columns,rotation=90,fontsize=7)
plt.tight_layout()
plt.savefig(out/'eda.png')
plt.show()
df.to_pickle(out/'base.pkl')
# %%
df = pd.read_pickle(out/'base.pkl').drop_duplicates('TransactionID')
# Contar solo operaciones de instantes anteriores con el mismo código.
df['previas'] = df.groupby('card1').cumcount() - df.groupby(['card1','TransactionDT']).cumcount()
phase = 2*np.pi*df.TransactionDT/86400
df['seno'], df['coseno'] = np.sin(phase), np.cos(phase)
for col in ['TransactionAmt','previas','dist1']:
    df[col] = np.log1p(df[col])
df['addr1'] = df.addr1.astype('string').fillna('ausente')
# Separar por tiempo en 60 % de entrenamiento, 20 % de validación y 20 % de prueba.
df['parte'] = np.searchsorted(df.TransactionDT.quantile([.6,.8]),df.TransactionDT)
print(df.groupby('parte').isFraud.agg(['size','mean']))
df.to_pickle(out/'datos.pkl')
# %%
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *

df = pd.read_pickle(out/'datos.pkl')
train, valid, test = [df[df.parte == i] for i in range(3)]
num = ['TransactionAmt','previas','seno','coseno','dist1','C1','C2','C4','C5','C6','C7','C8','C9','C10','C11']
cat = ['ProductCD','card4','card6','addr1']
# El pipeline aprende la imputación, el escalado y las categorías con los datos de entrenamiento.
prep = ColumnTransformer([
    ('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
    ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cat)])
model = make_pipeline(prep,LogisticRegression(max_iter=500,tol=.001,solver='liblinear'))
model.fit(train,train.isFraud)
p = model.predict_proba(valid)[:,1]
# Elegir en validación el umbral que mejor equilibra precisión y sensibilidad para fraude.
precision, recall, thresholds = precision_recall_curve(valid.isFraud,p)
f1 = 2*precision*recall/(precision+recall+1e-12)
threshold = thresholds[f1[:-1].argmax()]
# Comparar los dos umbrales con el mismo conjunto de prueba.
test = test.copy()
test['risk'] = model.predict_proba(test)[:,1]
for t in [.5,threshold]:
    pred = test.risk >= t
    print(t,confusion_matrix(test.isFraud,pred),classification_report(test.isFraud,pred,digits=4))
print('AUC',roc_auc_score(test.isFraud,test.risk))
valid = valid.copy()
valid['risk'] = p
pd.concat([valid,test]).to_pickle(out/'riesgo.pkl')
ConfusionMatrixDisplay.from_predictions(test.isFraud,pred,cmap='Blues')
plt.savefig(out/'matriz.png')
plt.show()
# %%
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
sample = pd.read_pickle(out/'datos.pkl').query('parte == 2').sample(6000,random_state=22)
x = StandardScaler().fit_transform(sample[['TransactionAmt','previas','seno','coseno']])
# La dirección es nominal. Dos códigos diferentes añaden distancia uno.
location = pd.get_dummies(sample.addr1,dtype=float).values / np.sqrt(2)
x = np.column_stack([x,location])
# Variar el radio de vecindad y mantener fijo el mínimo de puntos.
for eps in [.6,.8,1.0]:
    labels = DBSCAN(eps=eps,min_samples=10).fit_predict(x)
    inside = labels >= 0
    print(eps,len(set(labels[inside])),sum(~inside))
    if len(set(labels[inside])) > 1:
        print(silhouette_score(x[inside],labels[inside],sample_size=1500,random_state=22))
    if eps == .8:
        sample['grupo'] = labels
print(sample.groupby('grupo').TransactionAmt.agg(['size','median']).nlargest(6,'size'))
# Consultar la etiqueta real después de agrupar para medir el fraude dentro y fuera de los grupos.
print(sample.groupby(sample.grupo == -1).isFraud.agg(['size','mean']))
plt.figure(figsize=(7, 4))
plt.scatter(sample.previas,sample.TransactionAmt,c=np.where(sample.grupo==-1,'tomato','steelblue'),s=4)
plt.xlabel('Historial logarítmico')
plt.ylabel('Monto logarítmico')
plt.title('Ruido en rojo y grupos en azul')
plt.tight_layout()
plt.savefig(out/'grupos.png', dpi=150)
plt.show()
# %%
data = pd.read_pickle(out/'riesgo.pkl')
rng = np.random.default_rng(22)
# Cada episodio ofrece cinco verificaciones para cien operaciones.
def episode(rows, policy, epsilon=0, learn=False):
    budget = 5
    total = 0
    actions = np.zeros(3,int)
    # El estado combina la banda de riesgo con las verificaciones disponibles.
    risks = np.digitize(rows.risk,[.02,.05,.1,.2,.4])
    for i, fraud in enumerate(rows.isFraud):
        state = (risks[i],budget)
        available = 3 if budget else 2
        action = 0 if policy == 'aprobar' else Q[state][:available].argmax()
        if learn and rng.random() < epsilon:
            action = rng.integers(available)
        # La etiqueta real determina la recompensa después de elegir la acción.
        reward = ([-20,2,-1] if fraud else [1,-4,-1])[action]
        budget -= int(action == 2)
        actions[action] += 1
        total += reward
        if learn:
            # El valor futuro es cero si el episodio termina con esta operación.
            future = 0
            if i+1 < len(rows):
                future = Q[risks[i+1],budget,:3 if budget else 2].max()
            Q[state][action] += .05*(reward + .9*future - Q[state][action])
    return total, actions

Q = np.zeros((6,6,3))
pool = data.query('parte == 1')
history = []
for i in range(2000):
    rows = pool.iloc[rng.integers(len(pool),size=100)]
    score,_ = episode(rows,'agente',max(.02,1-i/1600),True)
    history.append(score)
print(np.mean(history[:100]),np.mean(history[-100:]))
fig, ax = plt.subplots(figsize=(7, 4))
pd.Series(history).rolling(100).mean().plot(
    ax=ax, xlabel='Episodio', ylabel='Recompensa media de 100 episodios'
)
plt.tight_layout()
plt.savefig(out/'agente.png', dpi=150)
plt.show()
# Evaluar ambas políticas en los mismos bloques de prueba y con la tabla Q fija.
test = data.query('parte == 2')
results = []
for policy in ['aprobar','agente']:
    runs = [episode(test.iloc[i:i+100],policy) for i in range(0,len(test)-99,100)]
    results.append([policy,np.mean([r[0] for r in runs]),*np.sum([r[1] for r in runs],axis=0)])
pd.DataFrame(results,columns=['politica','media','aprobar','bloquear','verificar']).to_csv(out/'politicas.csv',index=False)
# %%
print(pd.read_csv(out/'politicas.csv'))
