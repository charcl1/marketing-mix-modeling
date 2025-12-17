import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn import preprocessing
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

"""# Data Loading & Exploration"""

df = pd.read_csv('Sample Media Spend Data.csv')
df.head()

df.info()

df.describe()

df.isnull().sum()

"""# Data Cleaning & Feature Engineering"""

df = df.rename(columns={
    'Paid_Views': 'Paid_Youtube',
    'Organic_Views': 'Organic_Youtube',
    'Google_Impressions': 'Google',
    'Email_Impressions': 'Email',
    'Facebook_Impressions': 'Facebook',
    'Affiliate_Impressions': 'Affiliate'
})
print(df.columns)

clean_cols = ['Paid_Youtube', 'Organic_Youtube', 'Google', 'Email', 'Facebook', 'Affiliate', 'Overall_Views', 'Sales']

df[clean_cols].hist(
    bins=50,
    figsize=(12, 5)
)
plt.show()

"""Right skewed we may have to use log transformation after transforming for adstock and saturation effects"""

df['Calendar_Week'] = pd.to_datetime(df['Calendar_Week'])

df['Year'] = df['Calendar_Week'].dt.year
df['Month'] = df['Calendar_Week'].dt.month
df['Day'] = df['Calendar_Week'].dt.day
df['Week'] = df['Calendar_Week'].dt.isocalendar().week

df = df.drop(columns=['Calendar_Week'])

df = pd.get_dummies(df, columns=['Division','Week'], drop_first=True)

df.info()

corr_matrix = df.corr()
plt.figure(figsize=(50,50))
sns.heatmap(corr_matrix, annot=True)
plt.show()

"""Paid Views and Organic Views are highly correlated, both are part of the Youtube channel

Overall Views is highly correlated with Paid Views and Organic Views
"""

df = df.drop(['Overall_Views', 'Month','Year','Day'], axis=1)

"""Adstock + Saturation Transformation"""

#Calculate adstock and saturation transformation
def adstock_saturation_transform(spent, beta, alpha):
    transform = np.zeros_like(spent, dtype=float)
    for t in range(len(spent)):
        if t == 0:
            transform[t] = spent[t] ** alpha
        else:
            transform[t] = (transform[t-1] * beta + spent[t]) ** alpha
    return transform

media_cols = [
    'Paid_Youtube', 'Organic_Youtube','Google',
    'Email', 'Facebook', 'Affiliate'
]

#Parameter grids for adstock (beta) and saturation (alpha)
beta_grid = np.arange(0.1, 1.0, 0.1)
alpha_grid = np.arange(0.1, 1.0, 0.1)

X = df.drop(columns=['Sales'])
y = df['Sales']

#Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8, shuffle = False, random_state=42
)


from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=3, test_size = 20)


best_params_per_channel = {}

#Loop through each channel
for col in media_cols:
    best_r2 = -np.inf # Initialize best_r2 to negative infinity to capture any improvement
    best_combo = None

    #Loop through all possible beta and alpha values in the grid
    for beta in beta_grid:
        for alpha in alpha_grid:
            X_train_transformed = X_train.copy()
            X_train_transformed[col] = adstock_saturation_transform(
                X_train[col].values, beta, alpha
            )

            r2_scores = []
            #Perform cross validation; split data into training and validation sets for the current fold
            for train_idx, val_idx in tscv.split(X_train_transformed):
                X_cv_train = X_train_transformed.iloc[train_idx]
                X_cv_val = X_train_transformed.iloc[val_idx]
                y_cv_train = y_train.iloc[train_idx]
                y_cv_val = y_train.iloc[val_idx]

                #Run a linear regression model on the training fold
                model = LinearRegression()
                model.fit(X_cv_train, y_cv_train)
                y_pred = model.predict(X_cv_val)
                #Find r^2 score for this fold and store it
                r2_scores.append(r2_score(y_cv_val, y_pred))

            #Calculate the average r^2 across all folds
            avg_r2 = np.mean(r2_scores)

            #Find the best r^2 for the current channel
            if avg_r2 > best_r2:
                best_r2 = avg_r2
                best_combo = {'beta': beta, 'alpha': alpha}

    #Store the best beta and alpha for the current channel
    best_params_per_channel[col] = best_combo


print("Best Beta and Alpha per Channel:")
print(best_params_per_channel)

X_train_final = X_train.copy()
X_test_final = X_test.copy()

#Transform the training and testing data with the best beta and alpha paramaters for each channel
for col in media_cols:
    beta_best = best_params_per_channel[col]['beta']
    alpha_best = best_params_per_channel[col]['alpha']
    X_train_final[col] = adstock_saturation_transform(X_train[col].values, beta_best, alpha_best)
    X_test_final[col] = adstock_saturation_transform(X_test[col].values, beta_best, alpha_best)

"""Check if adstock and saturation transformation helped with making it less skewed


"""

clean_cols = ['Paid_Youtube', 'Organic_Youtube', 'Google', 'Email', 'Facebook', 'Affiliate']

X_train_final[clean_cols].hist(
    bins=50,
    figsize=(12, 5)
)
plt.show()

"""It didn't, so we will have to log transform"""

X_train_final[media_cols] = np.log1p(X_train_final[media_cols])
X_test_final[media_cols]  = np.log1p(X_test_final[media_cols])

y_train = np.log1p(y_train)
y_test = np.log1p(y_test)

clean_cols = ['Paid_Youtube', 'Organic_Youtube', 'Google', 'Email', 'Facebook', 'Affiliate']

X_train_final[clean_cols].hist(
    bins=50,
    figsize=(12, 5)
)
plt.show()

"""# Linear Regression Model"""

final_model = LinearRegression()
final_model.fit(X_train_final, y_train)
y_pred_train = final_model.predict(X_train_final)
test_r2 = r2_score(y_train, y_pred_train)
print("Train R²:", round(test_r2, 4))

y_pred_test = final_model.predict(X_test_final)
test_r2 = r2_score(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

print("Final Model Performance:")
print("Test R²:", round(test_r2, 4))
print("RMSE:", round(rmse, 4))


original_media_cols_for_df1_transform = [
    'Paid_Youtube', 'Organic_Youtube', 'Google',
    'Email', 'Facebook', 'Affiliate'
]

df1 = df.copy()

# Apply adstock and saturation transformations for all original media columns
for col in original_media_cols_for_df1_transform:
    beta_best = best_params_per_channel[col]['beta']
    alpha_best = best_params_per_channel[col]['alpha']
    df1[col] = adstock_saturation_transform(df1[col].values, beta_best, alpha_best)

# Apply log1p transformation for all original media columns and 'Sales'
df1[original_media_cols_for_df1_transform] = np.log1p(df1[original_media_cols_for_df1_transform])
df1['Sales'] = np.log1p(df1['Sales'])

df1.head()

X = df1.drop(columns=['Sales'])
y = df1['Sales']

from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

# Calculate VIF

#X_vif = X_train_final.copy()

for col in X.select_dtypes(include='bool').columns:
    X[col] = X[col].astype(int)


X = sm.add_constant(X)


vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i)
                 for i in range(X.shape[1])]


vif_data.head(10)

"""Email and Affiliate have a really high VIF."""



ols_model = sm.OLS(y, X)
standard_ols_results = ols_model.fit()

print(standard_ols_results.summary())

from statsmodels.regression.linear_model import yule_walker
from statsmodels.stats.stattools import durbin_watson

# Extract residuals from the initial OLS model
residuals = standard_ols_results.resid

# Estimate the autocorrelation coefficient (rho) using Yule-Walker equation
rho, _ = yule_walker(residuals, order=1)

print(f"Estimated autocorrelation coefficient (rho): {rho[0]:.4f}")

# Transform the dependent variable (y)
y_transformed = y - rho * y.shift(1)

# Transform the independent variables (X)
X_transformed = X.copy()
for col in X.columns:
    X_transformed[col] = X[col] - rho * X[col].shift(1)

# Drop the first row as it will contain NaN values after differencing
X_transformed = X_transformed.dropna()
y_transformed = y_transformed.dropna()

# Ensure X and y have matching indices after dropping NaN
common_index = X_transformed.index.intersection(y_transformed.index)
X_transformed = X_transformed.loc[common_index]
y_transformed = y_transformed.loc[common_index]

# Fit a new OLS model with the transformed data
cochrane_orcutt_model = sm.OLS(y_transformed, X_transformed)
cochrane_orcutt_results = cochrane_orcutt_model.fit()

print("\n--- Cochrane-Orcutt Regression Results ---")
print(cochrane_orcutt_results.summary())

# Compare Durbin-Watson statistics
print(f"\nOriginal OLS Durbin-Watson: {durbin_watson(standard_ols_results.resid):.4f}")
print(f"Cochrane-Orcutt OLS Durbin-Watson: {durbin_watson(cochrane_orcutt_results.resid):.4f}")

"""Check for Linear Assumptions"""

residuals = standard_ols_results.resid


plt.figure(figsize=(15, 7))

# Histogram of Residuals
ax1 = plt.subplot(1, 2, 1)
sns.histplot(residuals, kde=True, ax=ax1)
plt.title('Histogram of Residuals')
plt.xlabel('Residual Value')
plt.ylabel('Frequency')
plt.grid(True, linestyle='--', alpha=0.7)

# Q-Q Plot of Residuals
ax2 = plt.subplot(1, 2, 2)
sm.qqplot(residuals, line='45', fit=True, ax=ax2)
plt.title('Normal Q-Q Plot of Residuals')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

"""The residuals look to be normally distributed."""

# Fitted values vs residual plot
residuals = cochrane_orcutt_results.resid
fitted_values = cochrane_orcutt_results.fittedvalues

plt.figure(figsize=(10, 6))
sns.scatterplot(x=fitted_values, y=residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.title('Fitted Values vs. Residuals')
plt.xlabel('Fitted Values (Predicted Log Sales)')
plt.ylabel('Residuals')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

"""The fitted values vs residual plot shows linearity and some heteroscedasticity. We will address this by using robust standard errors."""


#Robust Standard Errors


X_transformed = sm.add_constant(X_transformed, prepend=True)


cochrane_orcutt_model = sm.OLS(y_transformed, X_transformed)

c_o_robust_ols_results = cochrane_orcutt_model.fit(cov_type='HC3')

print(c_o_robust_ols_results.summary())

"""DW test = 1.980,  suggests that there is no significant autcorrelation.

We will use Ridge Regression to handle multicollinearity

# Ridge Regression Model
"""

scaler = StandardScaler()

X_train_final_scaled = scaler.fit_transform(X_train_final)
X_test_final_scaled = scaler.transform(X_test_final)

# Increase the upper bound to explore higher alpha values
ridge_alpha_grid = np.logspace(-1, 1, 10)
ridge = Ridge()
param_grid = {'alpha': ridge_alpha_grid}
ridge_cv = GridSearchCV(ridge, param_grid, cv=tscv, scoring='r2')
ridge_cv.fit(X_train_final_scaled, y_train)

print("Best Ridge alpha:", ridge_cv.best_params_)
ridge_model = ridge_cv.best_estimator_


y_test_pred = ridge_model.predict(X_test_final_scaled)
test_r2 = r2_score(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print("Ridge Test R²:", test_r2)
print("RMSE:", rmse)

"""We saw autocorrelation in the OLS model, so we will have to handle it in the ridge model as well."""

X = X.drop(columns=['const'])
X.head()

feature_names = X.columns.tolist()

scaler = StandardScaler()

X = scaler.fit_transform(X)

ridge_model.fit(X, y)

y_full_pred_ridge = ridge_model.predict(X)

ridge_residuals_full = y - y_full_pred_ridge

dw_statistic_ridge_full = durbin_watson(ridge_residuals_full)

print(f"Durbin-Watson statistic for Ridge Regression residuals (full dataset): {dw_statistic_ridge_full:.4f}")


# Estimate the autocorrelation coefficient (rho) using Yule-Walker equation from the Ridge residuals
rho, _ = yule_walker(ridge_residuals_full, order=1)

# Transform the dependent variable (y)
y_co_transformed = y - rho[0] * y.shift(1)

# Transform the independent variables (X_full_scaled)
X_full_scaled_df = pd.DataFrame(X, columns=feature_names, index=df1.index)
X_co_transformed_df = X_full_scaled_df - rho[0] * X_full_scaled_df.shift(1)

# Drop the first row as it will contain NaN values after differencing
X_co_transformed = X_co_transformed_df.dropna().values
y_co_transformed = y_co_transformed.dropna()

# Re-index y_co_transformed
common_index = X_co_transformed_df.dropna().index
y_co_transformed = y_co_transformed.loc[common_index]

print("Shape of X after CO transformation:", X_co_transformed.shape)
print("Shape of y after CO transformation:", y_co_transformed.shape)


scaler = StandardScaler()

X_full_scaled = scaler.fit_transform(X_co_transformed)

ridge_model.fit(X_full_scaled, y_co_transformed)

y_full_pred_ridge = ridge_model.predict(X_full_scaled)

ridge_residuals_full = y_co_transformed - y_full_pred_ridge

dw_statistic_ridge_full = durbin_watson(ridge_residuals_full)

print(f"Durbin-Watson statistic for Ridge Regression residuals (full dataset): {dw_statistic_ridge_full:.4f}")

"""We will run train test split again to see if our alpha changes after using the Cochrane-Orcutt method"""

X_train, X_test, y_train, y_test = train_test_split(
    X_co_transformed, y_co_transformed, train_size=0.8, shuffle = False, random_state=42
)

scaler = StandardScaler()

X_train_final_scaled = scaler.fit_transform(X_train)
X_test_final_scaled = scaler.transform(X_test)

# Increase the upper bound to explore higher alpha values
ridge_alpha_grid = np.logspace(-1, 5, 100) # Now ranges from 0.1 to 100
ridge = Ridge()
param_grid = {'alpha': ridge_alpha_grid}
ridge_cv = GridSearchCV(ridge, param_grid, cv=tscv, scoring='r2')
ridge_cv.fit(X_train_final_scaled, y_train)

print("Best Ridge alpha:", ridge_cv.best_params_)
final_ridge_model = ridge_cv.best_estimator_

y_test_pred = final_ridge_model.predict(X_test_final_scaled)
test_r2 = r2_score(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print("Ridge Test R²:", test_r2)
print("RMSE:", rmse)

"""There is also heteroscedasticity, so we use bootstrapping to address it."""

def moving_block_bootstrap(X, y, block_length, n_samples):

    # Generates bootstrapped samples for time series data using the Moving Block Bootstrap method.

    n_obs = X.shape[0]
    bootstrapped_X = []
    bootstrapped_y = []

    # Ensure y is a numpy array for consistent indexing
    if isinstance(y, (np.ndarray, list)):
        y_arr = np.asarray(y)
    elif isinstance(y, pd.Series):
        y_arr = y.values
    else:
        raise TypeError("y must be a numpy array, pandas Series, or list.")

    # Calculate possible starting points for blocks
    # A block starting at 'i' will contain data from 'i' to 'i + block_length - 1'
    # So the last possible start index is n_obs - block_length
    possible_starts = np.arange(n_obs - block_length + 1)

    if len(possible_starts) == 0:
        raise ValueError("Block length is too large for the given data. Decrease block_length.")

    for _ in range(n_samples):
        # Determine how many blocks are needed to approximate the original length
        # We oversample a bit and then truncate to ensure length n_obs
        num_blocks_to_draw = int(np.ceil(n_obs / block_length))

        # Randomly select starting indices for the blocks
        selected_block_starts = np.random.choice(possible_starts, size=num_blocks_to_draw, replace=True)

        current_X_sample_blocks = []
        current_y_sample_blocks = []

        for start_idx in selected_block_starts:
            end_idx = start_idx + block_length
            current_X_sample_blocks.append(X[start_idx:end_idx])
            current_y_sample_blocks.append(y_arr[start_idx:end_idx])

        # Concatenate the blocks and truncate to original length if necessary
        boot_X = np.concatenate(current_X_sample_blocks)[:n_obs]
        boot_y = np.concatenate(current_y_sample_blocks)[:n_obs]

        bootstrapped_X.append(boot_X)
        bootstrapped_y.append(boot_y)

    return bootstrapped_X, bootstrapped_y

block_length = int(len(X_full_scaled) * 0.05)  # Example: 10% of total observations
if block_length < 1: block_length = 4 # Ensure at least 1
n_iterations = 1000 # Number of bootstrap iterations

print(f"Starting Moving Block Bootstrap with block_length={block_length} and n_iterations={n_iterations}")

# Run Moving Block Bootstrap & Refit Ridge Model ---
# Initialize arrays to store bootstrapped coefficients and intercepts
bootstrapped_coefficients = np.zeros((n_iterations, X_full_scaled.shape[1]))
bootstrapped_intercepts = np.zeros(n_iterations)

# Get bootstrapped samples using the previously defined function
bootstrapped_X_samples, bootstrapped_y_samples = moving_block_bootstrap(
    X_full_scaled,
    y_co_transformed,
    #y_co_transformed_for_bootstrap,
    block_length,
    n_iterations
)

# Loop through the bootstrapped samples, fit the Ridge model, and collect coefficients
for i in range(n_iterations):
    X_sample = bootstrapped_X_samples[i]
    y_sample = bootstrapped_y_samples[i]

    # Fit the final_ridge_model
    ridge_model.fit(X_sample, y_sample)

    bootstrapped_coefficients[i, :] = ridge_model.coef_
    bootstrapped_intercepts[i] = ridge_model.intercept_

print("Moving Block Bootstrap complete. Calculating statistics...")

# Calculate Mean Coefficients and Confidence Intervals ---
mean_coefficients_mbb = np.mean(bootstrapped_coefficients, axis=0)
std_coefficients_mbb = np.std(bootstrapped_coefficients, axis=0)
lower_bound_coef_mbb = np.percentile(bootstrapped_coefficients, 2.5, axis=0)
upper_bound_coef_mbb = np.percentile(bootstrapped_coefficients, 97.5, axis=0)

mean_intercept_mbb = np.mean(bootstrapped_intercepts)
lower_bound_intercept_mbb = np.percentile(bootstrapped_intercepts, 2.5)
upper_bound_intercept_mbb = np.percentile(bootstrapped_intercepts, 97.5)


coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Mean_Coefficient': mean_coefficients_mbb,
    'Std_Coefficient': std_coefficients_mbb,
    'Lower_CI_95%': lower_bound_coef_mbb,
    'Upper_CI_95%': upper_bound_coef_mbb
})

print("\nUpdated Coefficient Estimates (from Moving Block Bootstrap):")
print(coef_df)

# Display the row for 'Affiliate' from coef_df
display(coef_df[coef_df['Feature'] == 'Affiliate'])

mean_intercept_mbb

"""Both models have about the same r^2 and RMSE, signifying that multicollinearity does not have an impact on model fit and predictive accuracy.  However, the coefficients for the ridge model look to be more stable as expected, so we will use it over the linear model.

Affiliate, Paid Youtube, and Organic Youtube show that they are statistically insignificant and have a small effect size, suggesting they may not be worth considering.

# Budget Allocation
"""

division_z_week52_data = df[(df['Week_52'] == 1)]

division_z_week52_data.tail(1)
display(division_z_week52_data.head(10))

week_52_rows = df[df['Week_52'] == 1]

# Take the last Week 52 row for each division
last_week52_per_div = week_52_rows.tail(1)

last_week52_per_div.head(5)

media_cols = ['Email', 'Facebook', 'Google']

# Find division dummy columns
division_cols = [col for col in df.columns if col.startswith("Division_")]

# Initialize dictionary to store last Week 52 row per division
last_week52_per_div = {}

for div_col in division_cols:
    # Get rows where this division dummy = 1
    div_rows = week_52_rows[week_52_rows[div_col] == 1]

    # Take the last row
    last_row = div_rows[media_cols].iloc[-1]

    # Store it
    last_week52_per_div[div_col] = last_row

last_period_spend = pd.DataFrame(last_week52_per_div).T  # transpose so divisions are rows
last_period_spend.index.name = "Division"

total_last_period_spend = last_period_spend.sum(axis=0)

print(total_last_period_spend)

from scipy.optimize import minimize

ridge_model.intercept_

total_budget = 100000

model_final_scaler = scaler


last_log_sales_for_co = y.iloc[-1]

all_original_media_cols = [
    'Google',
    'Email', 'Facebook'
]

last_raw_media_spends_full = total_last_period_spend


X_untransformed_prev_full_vector = df1.drop(columns=['Sales']).iloc[-1]

def objective(spends):

    # Copy last period features (untransformed)
    current_features = X_untransformed_prev_full_vector.copy()
    ar_rho = rho[0]

    # Apply adstock + saturation for candidate spends
    for i, ch_name in enumerate(media_cols):
        beta = best_params_per_channel[ch_name]['beta']
        alpha = best_params_per_channel[ch_name]['alpha']

        prev_adstock_unlog = np.expm1(X_untransformed_prev_full_vector[ch_name])
        current_adstock_unlog = (prev_adstock_unlog * beta + spends[i]) ** alpha
        current_features[ch_name] = np.log1p(current_adstock_unlog)

    # Cochrane-Orcutt transform
    X_co_transformed = current_features - ar_rho * X_untransformed_prev_full_vector

    # Scale features
    X_scaled = scaler.transform(X_co_transformed.values.reshape(1, -1))

    # Predict log sales using per-feature coef lookup
    predicted_transformed_log_sales = 0
    for feat in X_untransformed_prev_full_vector.index:  # loop over all features
        coef = coef_df.loc[coef_df['Feature'] == feat, 'Mean_Coefficient'].values[0]
        feat_idx = X_untransformed_prev_full_vector.index.get_loc(feat)
        predicted_transformed_log_sales += X_scaled[0, feat_idx] * coef

    # Add intercept from MBB
    predicted_transformed_log_sales += mean_intercept_mbb

    # Inverse CO transformation
    predicted_log_sales_at_t = ar_rho * last_log_sales_for_co + predicted_transformed_log_sales


    # Return negative sales for maximization
    return -np.exp(predicted_log_sales_at_t)

#Budget Constraints
constraint = {'type': 'eq', 'fun': lambda x: np.sum(x) - total_budget}
bounds = [(0, total_budget) for _ in media_cols]
x0 = np.full(len(media_cols), total_budget / len(media_cols))

#Calculate optimal spending for each channel
result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=[constraint])

optimal_spends = result.x
predicted_sales = -result.fun

print("\n=== Optimal Budget Allocation ===")
for ch, val in zip(media_cols, optimal_spends):
    print(f"{ch:<25} ${val:,.0f}")
print(f"\nPredicted Sales: {predicted_sales:,.2f}")

"""Insights & Recommendations:

Based on the model, the media spending priority should be Email, Facebook, Organic Youtube, and Google.

With a $100,000 budget, the model suggests the following budget allocation:

Email $64,504

Facebook $32,662

Google $2,834

The predicted sales for this budget allocation are $387,714.58
"""