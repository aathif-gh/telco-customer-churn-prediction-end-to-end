import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

def load_and_preprocess():
    df = pd.read_csv('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors = 'coerce')
    df = df.dropna(subset=['TotalCharges']).reset_index(drop=True)

    #Target encoding 
    df['Churn'] = df['Churn'].map({ 'Yes' : 1, 'No' : 0 })

    X = df.drop(['Churn', 'customerID'], axis=1)
    y = df['Churn']

    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    #We standardize the numerical features and encode the categorical featurres. The reason is that the numerical features have different scales and we want to bring them to a common scale. The categorical features are encoded using one-hot encoding because they are nominal features.
    #The main purpose of one hot encoding categorical values is to convert categorical variables into a format that can be provided to machine learning algorithms to improve predictions. One-hot encoding creates new binary columns for each category in the original column, allowing the model to understand the presence or absence of each category without implying any ordinal relationship between them.
    #This is how onehotencoding works: For each unique category in the original column, a new binary column is created. If a row belongs to that category, the corresponding binary column will have a value of 1; otherwise, it will have a value of 0. This way, the model can learn from the presence or absence of each category without assuming any inherent order among them.
    #for example if we have a column 'Color' with categories 'Red', 'Green', and 'Blue', one-hot encoding will create three new columns: 'Color_Red', 'Color_Green', and 'Color_Blue'. If a row has the value 'Red' in the original 'Color' column, the corresponding row in the new columns will be [1, 0, 0], indicating that it belongs to the 'Red' category. If another row has the value 'Green', it will be represented as [0, 1, 0], and if it has 'Blue', it will be [0, 0, 1]. This allows the model to learn from the presence of each color without assuming any order among them.

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])

    #Train-test-split

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    #here random state means that we want to have the same split every time we run the code. Stratify means that we want to have the same proportion of classes in the train and test sets as in the original dataset.
    #here by classes we mean the target variable 'Churn' which has two classes: 0 and 1. Stratifying ensures that both the train and test sets have a similar distribution of these classes, which is important for training and evaluating the model effectively.
    
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    #Why do we do this before model training? We do this to ensure that the same transformations are applied to both the training and testing data. By fitting the preprocessor on the training data, we learn the parameters (such as mean and standard deviation for scaling, and the categories for encoding) from the training set. Then, when we transform both the training and testing data, we apply those same parameters, ensuring consistency in how the features are processed across both datasets. This is crucial for the model to perform well on unseen data d
    
    #Save the preprocessor for later use in the model training and deployment stages
    os.makedirs("models", exist_ok=True)
    joblib.dump(preprocessor, 'models/preprocessor.joblib')
#tHE REASON WE SAVE THE PREPROCESSOR IS BECAUSE WE WANT TO USE THE SAME PREPROCESSOR TO TRANSFORM THE NEW DATA THAT WE WILL USE FOR PREDICTION. IF WE DO NOT SAVE THE PREPROCESSOR, WE WILL HAVE TO FIT A NEW PREPROCESSOR ON THE NEW DATA, WHICH MAY NOT BE THE SAME AS THE ONE USED FOR TRAINING, AND THIS CAN LEAD TO INCONSISTENCIES IN THE PREDICTIONS.

    print("Preprocssing sucessfull")
    print(f"Training shape : {X_train_transformed.shape }")
    print(f"Testing shape : {X_test_transformed.shape }")

    return X_train_transformed, X_test_transformed, y_train, y_test, preprocessor
if __name__ == "__main__":
    load_and_preprocess()
