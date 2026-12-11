import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder , StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

phones = pd.read_csv("phones.csv")
print(phones.head())

print("\nrows , columns:", phones.shape)
print(phones.isna().sum().sum() , "missing values")
print("\n",phones["brand"].value_counts(),sep="") # to check how many phones per brand
print("\n" , phones["price_rs"].describe().round() , sep="")# to get all the maths display


phones["has_box"] = phones["has_box"].map({"yes":1 , "no":0})   
phones["has_bill"] = phones["has_bill"].map({"yes":1 , "no":0})
phones["condition"] = phones["condition"].map({"fair":1 , "good":2 , "like_new":3})

x = phones.drop(columns="price_rs")
y = phones["price_rs"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2 , random_state=42)

num = ["age_months","ram_gb","storage_gb","condition"]
cat = ["brand"]
binary = ["has_box","has_bill"]

enc = OneHotEncoder(drop="first" , sparse_output= False , handle_unknown="ignore")
cat_train  = enc.fit_transform(x_train[cat])
cat_test = enc.transform(x_test[cat])

scaler = StandardScaler()
num_train = scaler.fit_transform(x_train[num])
num_test = scaler.transform(x_test[num])

print("mean:" , scaler.mean_.round(1))
print("std:" , scaler.scale_.round(1))

def glue(num_part , cat_part , x_part):
    return pd.concat([
        pd.DataFrame(num_part , columns= num) ,
        pd.DataFrame(cat_part , columns=enc.get_feature_names_out()),
        x_part[binary].reset_index(drop=True)] , axis=1
    )

train_ready = glue(num_train,cat_train,x_train)
test_ready = glue(num_test,cat_test,x_test)

model = LinearRegression()
model.fit(train_ready,y_train)


pred = model.predict(test_ready)

for real, p in zip(y_test,pred):
    print(f" real rs{real:>6} model rs{p:>8.0f}")

print("MAE:" , round(mean_absolute_error(y_test,pred)))
print("R2:", round(r2_score(y_test, pred), 3))


#printing the weights 
# printing the weights
for name, w in sorted(zip(train_ready.columns, model.coef_), key=lambda pair: abs(pair[1]), reverse=True):
    print(f"{name:<16} {w:>9.3f}")


# FROM HERE I CHANGED THE CODE TO GET BETTER MAE AND R2 .
#ALSO ADDED ONE COLUMN TO THE CSV FILE NAMED AS PERFORMANCE TO GET BETTER PREDICYION.
# CHANGED THE BRAND COLUMN TO GET ENCODED BECAUSE OF BRAND APPLE .
# I ENCODED CONDITION AND PERFORMANCE FROM HERE AND PUT APPLE AS YES/NO (BINARY FORM).
# PREDICT LOG(PRICE) AND GET IT THROUGH THE NP.EXP() TO REDUCE THE ERROR AS WE KNOW THE PHONE LOOSES ITS VALUE IN PERCENTAGE .
                 
                 #NEW CODE

phones  = pd.read_csv("phone_change.csv")

phones["is_apple"] = (phones["brand"] == "apple").astype(int)
phones["has_box"] = phones["has_box"].map({"yes":1 , "no":0})
phones["has_bill"] = phones["has_bill"].map({"yes":1 , "no":0})


x = phones.drop(columns=["price_rs","brand"])
y = np.log(phones["price_rs"])

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

cat=["performance","condition"]
binary=["is_apple","has_box","has_bill"]
num=["age_months","ram_gb","storage_gb"]

enc = OneHotEncoder(drop="first" , sparse_output=False, handle_unknown="ignore")
cat_train = enc.fit_transform(x_train[cat])
cat_test = enc.transform(x_test[cat])

scaler = StandardScaler()
num_train = scaler.fit_transform(x_train[num])
num_test = scaler.transform(x_test[num])


def glue(num_part, cat_part, x_part):
    return pd.concat([
        pd.DataFrame(num_part, columns=num).reset_index(drop=True),
        pd.DataFrame(cat_part, columns=enc.get_feature_names_out()),
        x_part[binary].reset_index(drop=True),
    ], axis=1)


train_ready = glue(num_train,cat_train,x_train)
test_ready  = glue(num_test,cat_test,x_test)

model = LinearRegression()
model.fit(train_ready, y_train)


pred_rs = np.exp(model.predict(test_ready))   # back to rupees
real_rs = np.exp(y_test)
print("\n===== PART B: test phones =====")
for real, p in zip(real_rs, pred_rs):
    print(f"real Rs {real:>6.0f}   model Rs {p:>7.0f}")
print("MAE:", round(mean_absolute_error(real_rs, pred_rs)))
print("R2 :", round(r2_score(real_rs, pred_rs), 3))