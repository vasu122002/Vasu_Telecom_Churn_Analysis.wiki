**Problem statement**


Orange S.A., formerly France Télécom S.A., is a French multinational telecommunications corporation. The Orange Telecom's Churn Dataset, consists of cleaned customer activity data (features), along with a churn label specifying whether a customer canceled the subscription.
Explore and analyze the data to discover key factors responsible for customer churn and come up with ways/recommendations to ensure customer retention.

**Uploading dataset from the drive**

from google.colab import drive
drive.mount('/content/drive')

`importing libraries`

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns

data = pd.read_csv('/content/drive/MyDrive/data/Telecom Churn.csv')
data.head()

** Applying EDA process**
_printing  first five rows_

data.head()

**Is there any null value in the data and checking the data type of the columns**
data.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 3333 entries, 0 to 3332
Data columns (total 20 columns):
 #   Column                  Non-Null Count  Dtype  
---  ------                  --------------  -----  
 0   State                   3333 non-null   object 
 1   Account length          3333 non-null   int64  
 2   Area code               3333 non-null   int64  
 3   International plan      3333 non-null   object 
 4   Voice mail plan         3333 non-null   object 
 5   Number vmail messages   3333 non-null   int64  
 6   Total day minutes       3333 non-null   float64
 7   Total day calls         3333 non-null   int64  
 8   Total day charge        3333 non-null   float64
 9   Total eve minutes       3333 non-null   float64
 10  Total eve calls         3333 non-null   int64  
 11  Total eve charge        3333 non-null   float64
 12  Total night minutes     3333 non-null   float64
 13  Total night calls       3333 non-null   int64  
 14  Total night charge      3333 non-null   float64
 15  Total intl minutes      3333 non-null   float64
 16  Total intl calls        3333 non-null   int64  
 17  Total intl charge       3333 non-null   float64
 18  Customer service calls  3333 non-null   int64  
 19  Churn                   3333 non-null   bool   
dtypes: bool(1), float64(8), int64(8), object(3)
memory usage: 498.1+ KB

** Checking correlation **
making a hisplot of correlation to check dependency of columns and how columns are related to each other negative way or in a positive way but the correlation  between each column is very less.

plt.figure(figsize  = (20,10))
sns.heatmap(data.corr() , annot  = True)

![image](https://user-images.githubusercontent.com/71039266/194721009-7f0203ed-b57e-4f61-abb6-32e199578cd2.png)

**Analyzing target variable ('Churn column') **

plt.figure(figsize  = (9,5))
data['Churn'].value_counts().plot(kind  = 'bar',color  = ['green' , 'blue'] , edgecolor  = 'red')
plt.title('How many coustomer cancelled the subscription')
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194721186-5d563628-eedb-4ef9-a257-079c69a21d4f.png)

**Analyzing  Area code column on behalf of  target variable. Here we make a pie chart to know what's the percentages of customers in a particular area **

label  =  data['Area code'].value_counts().index
plt.figure(figsize  = (8,8))
plt.pie(data['Area code'].value_counts(),explode  = (0.2 ,0.1,0.1) , labels  = label , autopct  = '%2.1f%%' , shadow  =  True , startangle  =  90)
plt.title('which area has more coustomers')
plt.show()

![x](![image](https://user-images.githubusercontent.com/71039266/194721422-1fbeec44-91f2-478c-bace-b5c15ccece51.png))

**Customer cancelation ratio on the behalf of area code with respect Churn**
plt.figure(figsize  = (8,5) )

sns.countplot('Area code' , hue  = 'Churn' , data  = data)
plt.title('ratio of customers, Is the customer  cancelled the subscription or not')
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194721506-1d7aa146-530d-405d-8a04-f4fa80238078.png)

**Checking outliers on minutes , calls , charges **

plt.figure(figsize  = (20,8))
sns.boxplot(data  = data.loc[: ,'Total day minutes':'Total intl charge' ])

![image](https://user-images.githubusercontent.com/71039266/194721657-039656b0-0fe6-42c7-82ed-0b9c152a39d7.png)

**Detail of charges if customer had cancel the subscription.**
# here we check, Is charges columns are making impact on 'Churn' column

# when the churn is equal True then the charges
df = data[data['Churn'] == True]
x  = df.loc[:,'Total day charge':'Total intl charge':3]
sns.barplot(x  = x.mean().index ,  y  = x.mean())
plt.title("Charges average if Customers cancel their subscription")
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194721859-29382d25-46ab-466d-afed-faddbadbcfc8.png)

# when the churn is equal False then the charges

df = data[data['Churn'] == False]
y  = df.loc[:,'Total day charge':'Total intl charge':3]
sns.barplot(x  = y.mean().index ,  y  = y.mean())
plt.title("Charges average if Customers did't cancel their subscription")
plt.show()

** Customers Churn according to State **
# Here we find the which state has more churn and not churned customer

plt.figure(figsize  = (20,12))
sns.countplot('State' , hue  = 'Churn' , data  = data)
plt.title('ratio of cancelation of subscription on the behalf of state')
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194722081-7d6fa9fa-cf7d-47c8-8b7d-d398c0ee51f4.png)

**Churn ratio if customer did't have International plan or have international plan**

intl_data  =  data[data['International plan'] != 'Yes']
sns.barplot( x = intl_data['Churn'].value_counts().index ,y =  intl_data['Churn'].value_counts() )

plt.title(" Those subscribers who  did't have the international plan and they cancel the subscription")
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194722204-2cb9a2ac-d5e0-4ab0-bde1-e3861be315a3.png)

intl_data  =  data[data['International plan'] == 'Yes']
sns.barplot(x  =intl_data['Churn'].value_counts().index , y = intl_data['Churn'].value_counts())
plt.title(" Those subscribers who have the international plan and they cancel the subscription")
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194722230-7c15b2d1-91c1-4584-a143-403e498310c8.png)

**Analyzing voice mail plan column**
#If customer has voice mail plan

plt.figure(figsize  = (6,8))
df_t = data[data['Voice mail plan'] == "Yes"]
label  = df_t['Churn'].value_counts().index
plt.pie(df_t['Churn'].value_counts() ,explode  = (0,0.1), labels = label , autopct  = '%2.2f%%' , shadow  = True , startangle  = 90)
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194722364-a4e78a34-cff6-4753-8602-5f15f8760768.png)

#If customer did't has voice mail plan
plt.figure(figsize  = (6,8))
df_t = data[data['Voice mail plan'] == "No"]
label  = df_t['Churn'].value_counts().index
plt.pie(df_t['Churn'].value_counts() ,explode  = (0,0.1), labels = label , autopct  = '%2.2f%%' , shadow  = True , startangle  = 90)
plt.show()

![image](https://user-images.githubusercontent.com/71039266/194722382-a3bf01ff-ee5a-4119-bc99-42c5627a34cb.png)

**Analyzing customer service columns**

#Ratio of cancelation if the customer service call is less than three.

csc  = data[data['Customer service calls'] <= 3]
csc['Churn'].value_counts().plot(kind  = 'bar' , color  =  ['pink' ,'skyblue'])

![image](https://user-images.githubusercontent.com/71039266/194722499-559fd7a0-d5f0-4c1f-92c6-07bfeeac8d0d.png)


#Ratio of cancelation if the customer service call is greater then three.

csc  = data[data['Customer service calls'] > 3]
csc['Churn'].value_counts().plot(kind  = 'bar' , color  = ['skyblue' , 'pink'])

![image](https://user-images.githubusercontent.com/71039266/194722545-d12b8b0d-4a51-47dd-bfb1-55f33951618f.png)

**plotting a pairplot**

sns.pairplot(data  =  data  , hue = 'Churn')

                              ![image](https://user-images.githubusercontent.com/71039266/194722616-7f84aa2e-55ab-4872-ad82-822cdc663a46.png)





