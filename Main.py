from sklearn.neighbors import KNeighborsClassifier
import pandas as pd


train_data=pd.read_csv('./Dataset/Training.csv')
test_data=pd.read_csv('./Dataset/Testing.csv')

train_target=train_data.iloc[:,132:133]
train_label=train_data.iloc[:,:132]

test_target=test_data.iloc[:,132:133]
test_label=test_data.iloc[:,:132]

#print(test_label.head())
#print(test_target.head())

model=KNeighborsClassifier()

model.fit(train_label,train_target)

prediction=model.predict(test_label)

Right=0
Wrong=0
for i in range(0,len(prediction)):
    if prediction[i]==test_target.iloc[i,0]:
        Right+=1
    elif prediction[i]!=test_target.iloc[i,0]:
        Wrong+=1

print(f"{Right=}\n{Wrong=}")
