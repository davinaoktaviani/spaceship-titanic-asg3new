from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

def create_preprocessing_pipeline():

    categorical = [
        'HomePlanet','CryoSleep','Destination','VIP','Deck','Side'
    ]

    numerical = [
        'Age','RoomService','FoodCourt','ShoppingMall',
        'Spa','VRDeck','Cabin_num','Group_size','TotalSpending'
    ]

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numerical),
        ('cat', cat_pipeline, categorical)
    ])

    return preprocessor