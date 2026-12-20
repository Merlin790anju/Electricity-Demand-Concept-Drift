# \# Electricity Demand Forecasting Under Concept Drift

# 

# \## Comparative Analysis of Concept Drift Detection and Model Adaptation Strategies for Electricity Demand Forecasting Using Machine Learning

# 

# \### 1. Project Overview

# 

# Electricity demand changes over time due to variations in consumer behaviour, weather conditions, seasonal patterns, and other external factors. These changes can cause \*\*concept drift\*\*, where the underlying data patterns change and a machine learning model's predictive performance may deteriorate.

# 

# This project investigates concept drift detection and model adaptation strategies for electricity demand forecasting using machine learning techniques.

# 

# The study compares a baseline forecasting model with different drift detection and adaptation approaches to understand their effectiveness in handling changing electricity consumption patterns.

# 

# \### 2. Objectives

# 

# \- Develop a machine learning model for electricity demand forecasting.

# \- Investigate concept drift in electricity consumption data.

# \- Implement and compare ADWIN and Page-Hinkley drift detectors.

# \- Evaluate incremental learning and rolling-window retraining.

# \- Study ADWIN-triggered model adaptation.

# \- Compare forecasting performance using MAE and RMSE.

# 

# \### 3. Dataset

# 

# \*\*Dataset:\*\* Electricity Load Diagrams 2011–2014

# 

# \*\*Source:\*\* \[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)

# 

# The dataset contains electricity consumption measurements collected at 15-minute intervals.

# 

# Preprocessing involved:

# \- Selecting consistently available customers.

# \- Aggregating electricity demand.

# \- Handling missing and anomalous readings.

# \- Creating time-series forecasting features.

# 

# The final processed dataset contains approximately 140,255 observations.

# 

# \### 4. Methodology

# 

# The project follows these stages:

# 

# 1\. Data collection and preprocessing.

# 2\. Feature engineering using lag variables.

# 3\. Baseline electricity demand forecasting.

# 4\. Concept drift detection.

# 5\. Model adaptation.

# 6\. Performance evaluation and comparison.

# 

# \### 5. Algorithms Used

# 

# | Component | Algorithm |

# |---|---|

# | Baseline forecasting | Random Forest Regressor |

# | Drift detection | ADWIN |

# | Drift detection | Page-Hinkley |

# | Incremental learning | SGD Regressor |

# | Model adaptation | Rolling-window Random Forest |

# | Adaptive learning | ADWIN-triggered SGD |

# 

# \### 6. Experimental Results

# 

# The following results were obtained using a chronological train-test split.

# 

# | Model | MAE | RMSE |

# |---|---:|---:|

# | Baseline Random Forest | 2836.63 | 4035.93 |

# | Incremental SGD | 2946.79 | 4247.14 |

# | Rolling-window Random Forest | 2997.27 | 4435.55 |

# | ADWIN-triggered SGD | 2957.02 | 4251.65 |

# 

# \*\*Observation:\*\* The baseline Random Forest achieved the lowest overall MAE and RMSE in this experiment. The tested adaptation strategies did not improve overall forecasting accuracy.

# 

# This demonstrates that adaptation is not automatically beneficial and that its effectiveness depends on the model, detector configuration, and adaptation strategy.

# 

# \### 7. Evaluation Metrics

# 

# \- \*\*Mean Absolute Error (MAE):\*\* Measures the average absolute difference between actual and predicted electricity demand.

# \- \*\*Root Mean Squared Error (RMSE):\*\* Measures prediction error while penalizing larger errors more strongly.

# 

# \### 8. Technologies Used

# 

# \- Python

# \- Pandas

# \- NumPy

# \- Scikit-learn

# \- River

# \- Matplotlib

# \- Streamlit

# 

# \### 9. Project Structure

# 

# ```text

# Electricity-Demand-Concept-Drift/

# │

# ├── app.py

# ├── demo.py

# ├── baseline\_model.py

# ├── drift\_detection.py

# ├── adaptive\_model.py

# ├── adwin\_adaptive\_model.py

# ├── rolling\_window\_model.py

# ├── preprocess\_data.py

# │

# ├── dataset/

# │   ├── processed\_electricity.csv

# │   ├── forecasting\_features.csv

# │   ├── final\_model\_comparison.csv

# │   └── prediction result files

# │

# ├── .gitignore

# └── README.md

# ```

# 

# \### 10. Running the Project

# 

# Clone the repository:

# 

# ```bash

# git clone https://github.com/Merlin790anju/Electricity-Demand-Concept-Drift.git

# cd Electricity-Demand-Concept-Drift

# ```

# 

# Create a virtual environment:

# 

# ```bash

# python -m venv env

# ```

# 

# Activate it on Windows:

# 

# ```bash

# env\\Scripts\\activate

# ```

# 

# Install dependencies:

# 

# ```bash

# pip install numpy pandas scikit-learn matplotlib river streamlit plotly

# ```

# 

# Run the Streamlit application:

# 

# ```bash

# streamlit run app.py

# ```

# 

# \### 11. Limitations and Future Scope

# 

# \- The experiment uses one electricity consumption dataset.

# \- Drift detection results depend on detector parameters.

# \- Detected changes are statistical alerts and do not necessarily establish actual concept drift.

# \- Further experiments with multiple datasets and forecasting algorithms are required.

# \- Future work can investigate more advanced adaptive learning methods and real-time electricity demand monitoring.

# 

# \### 12. Conclusion

# 

# This project presents a comparative study of concept drift detection and model adaptation strategies for electricity demand forecasting.

# 

# The experimental findings highlight the importance of evaluating both forecasting accuracy and adaptation behaviour when developing machine learning systems for evolving time-series data.

# 

# \---

# 

# \*\*Project Type:\*\* M.Tech Computer Science and Engineering – Advanced Machine Learning Minor Project

# 

# \*\*Author:\*\* Merlin Sara Biju

# 

# \*\*GitHub Repository:\*\* https://github.com/Merlin790anju/Electricity-Demand-Concept-Drift

