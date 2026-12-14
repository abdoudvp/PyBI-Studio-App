# prompt history for PyBI Studio

this is the real prompts i used to build PyBI Studio. the ai is claude opus 5.5. before the prompts i gave the ai one pdf, PyBI_Studio_Complete_Practical_Project_ING4.pdf, it is the full project description. the ai must follow it from the start. my english is simple and not perfect, so dont look for perfect words. read it from top to bottom. each prompt makes one part of the project. at the end of each prompt i write what it makes.

## p1 the idea

first read the pdf i attached, it is my complete project description. follow its core idea and requirements as the base and dont change them. now my brainstorm is this. i wanna make a tool similair to power bi but in my own style. it is for my school project and it works with data so the numbers must be correct. it is a local app, it runs in the browser but the data stay on my computer and it never calls an outside service. it must do all of this. import data from files, show the table and stats and types, clean the data, make charts, make a dashboard with kpis, and do machine learning to predict things. maybe also a small chat to ask about the data, that is optional. can u help me. first tell me what is possible and what is hard, then start building it.

result: docs with master prompt, feasibility report and architecture

## p2 setup and load data

ok now make the project. use python and streamlit becuase i know them a little. the app must open any table file like csv excel parquet and guess the columns and the types by itself. no hard coded colum names. make a folder pybi and inside it core ml and ui. core and ml must not use streamlit so i can test them with no browser. first do the loading. read the file, find the delimiter and the encoding, guess if a column is number or text or date or id. if one bad value is in a number column, keep the column as text and tell me wich values are bad. also ids like 00123 stay text and big integers dont go through float. make tests with pytest where i count the numbers by hand and not by calling the same function.

result: app.py, pybi core loader.py and parsing.py, tests test_loader.py

## p3 profile and health

now the profiling. for each column show type, how many missing, how many distinct, min max mean median standard deviation and quartiles. show the distribution of one chosen column and the correlation between number columns. make a health score for the whole table and show the formula of the score on the screen. find the id colum and the row number column even when there is duplicates. find duplicate rows and say how many. also list the warnings like a column that is always the same.

result: pybi core profiling.py, tests test_loader.py

## p4 cleaning with a recipe

now the cleaning. the original data must never change. instead make a list of steps and every time replay all steps on the original data. steps are: delete missing, fill missing with mean median mode or a value, delete duplicates, change type and show wich values did not convert, tidy text like title case or trim spaces, replace values, remove outliers with iqr clip or delete, rename columns, drop columns, make a new column from a calculation, take date parts. before i apply a step show me what it will change with numbers. i can remove a step later. save the steps to json and the clean data to csv.

result: pybi core cleaning.py, tests test_cleaning.py

## p5 filters metrics charts

now filters metrics and charts. filters: by category, by number range, by date. metrics are the kpis like sum mean median count distinct count min max and standard deviation. there must be only one place that computes the totals so the kpi the chart and the export all give the same number. if a sum has only missing values show missing not zero. charts: bar line area pie donut scatter with trend line histogram box violin treemap and correlation heatmap. only show columns that fit the chart. for each chart i pick the aggregation, title, axis label, sort, top n and group by date. use colors safe for color blind people and never more than 8 colors.

result: pybi core filters.py metrics.py charts.py, tests test_bi.py

## p6 dashboard and report

now the dashboard page. it has filters and kpis and charts all connected. when i change a filter the kpis and the charts and the row count all update together. add a small bar that shows rows imported then rows after cleaning then rows after filter so i always know what data i am looking at. then the report builder. i can add edit copy move and remove charts, save to json and load it back with checking, and export a standalone html file. when i open a new dataset keep only the charts filters and kpis that still fit and tell me what was removed and why.

result: pybi core report.py, pybi ui state.py and dashboard page, tests test_bi.py

## p7 machine learning

now the machine learning. regression with linear ridge decision tree and random forest. classification with logistic regression svc with linear rbf and polynomial naive bayes knn decision tree and random forest. the most importent thing is no leakage. split first, then fit the imputation encoding and scaling only on the train rows. use a sklearn pipeline. show the parameters in simple words. metrics: mae rmse and r squared for regression, and accuracy precision recall f1 confusion matrix and roc auc for classification. always show a naive baseline so i see if the model is better than just guessing. plots: actual vs predicted, residuals, confusion matrix, roc and feature importance. if accuracy is high but recall is zero then the model is useless, tell me clearly.

result: pybi ml models.py training.py evaluation.py plots.py, tests test_ml.py

## p8 ask data and insights

now add a chat box called ask data. the user write a question in simple english like what is the total revenue by region and the app turns it into a query and runs it through the metrics part so the number is always correct. show how it computed the answer. if it does not understand part of the question, say so and never guess. it stays offline, no api key. also make an insights page that says true things about the data on its own, like this column has 30 percent missing.

result: pybi core assistant.py insights.py, tests test_assistant.py

## p9 tests and sample data

now finish the code and write tests for evrything. tests for the happy path and for broken things: empty file, wrong format, missing column, only one class, a column that is always the same, text inside a number column. a test that changing the test rows does not change the preprocessing, to prove no leakage. make three fake datasets in a folder sample_data called sales, education and industrial sensors and a script that makes them. every page must run end to end with the streamlit app test.

result: sample_data and generate.py, tests conftest.py and test_app.py

## p10 fix problems and report

i tested in the browser and i saw smal problems. the histogram of a whole number column shows gaps that are not in the data, fix it to one bar for each whole number. a model with high accuracy but zero recall showed green arrows like it is good, fix it to warn me. the donut labels touch the title, fix the spacing. after each fix add a test for it. then write a readme that says how to run the app and a short demo. also make a report document that explains the app with screenshots and this list of prompts.

result: fixes in charts.py and evaluation.py, readme, docs report
