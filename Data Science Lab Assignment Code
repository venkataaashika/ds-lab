# =====================================================================
# Data Science Lab - R Programming Assignment (Q1 to Q5 in ONE script)
# BASE R VERSION: no package installation needed
# Every plot opens in its OWN window and is also saved in the R_plots folder
# =====================================================================
library(MASS)    # comes with R (parcoord)
library(class)   # comes with R (k-NN)
library(rpart)   # comes with R (decision tree)

graphics.off()   # close any old plot windows

# ---- Helpers: open a new plot window / save the current plot as PNG ----
plot_dir <- file.path(getwd(), "R_plots")
dir.create(plot_dir, showWarnings = FALSE)
new_win <- function(w = 10, h = 7) dev.new(width = w, height = h)
save_plot <- function(name) {
  try({
    dev.copy(png, filename = file.path(plot_dir, paste0(name, ".png")),
             width = 1000, height = 700)
    dev.off()
  }, silent = TRUE)
}
cols3 <- c("red", "darkgreen", "blue")


# =====================================================================
# Q1. Data Import, Preprocessing and Descriptive Statistics (Titanic)
# =====================================================================
url_titanic <- "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
titanic <- read.csv(url_titanic, stringsAsFactors = FALSE)

# Structure, dimensions, summary
str(titanic)
cat("Dimensions (rows, cols):", dim(titanic), "\n")
head(titanic)
summary(titanic)

# Missing values
print(colSums(is.na(titanic)))
print(colSums(titanic == "", na.rm = TRUE))

titanic$Cabin[titanic$Cabin == ""] <- NA
titanic$Embarked[titanic$Embarked == ""] <- NA

get_mode <- function(x) {
  x <- x[!is.na(x)]
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}

titanic$Age[is.na(titanic$Age)] <- median(titanic$Age, na.rm = TRUE)
titanic$Embarked[is.na(titanic$Embarked)] <- get_mode(titanic$Embarked)
titanic$Cabin <- NULL                        # drop Cabin (too many missing)
print(colSums(is.na(titanic)))

# Duplicates
cat("Duplicate rows:", sum(duplicated(titanic)), "\n")
titanic <- titanic[!duplicated(titanic), ]
cat("Rows after removing duplicates:", nrow(titanic), "\n")

# Descriptive statistics (skewness and kurtosis written by hand)
skewness <- function(x) {
  x <- x[!is.na(x)]; m <- mean(x)
  mean((x - m)^3) / (mean((x - m)^2))^1.5
}
kurtosis <- function(x) {
  x <- x[!is.na(x)]; m <- mean(x)
  mean((x - m)^4) / (mean((x - m)^2))^2
}
desc_stats <- function(x) {
  c(Mean     = mean(x, na.rm = TRUE),
    Median   = median(x, na.rm = TRUE),
    Mode     = as.numeric(get_mode(x)),
    Variance = var(x, na.rm = TRUE),
    Std_Dev  = sd(x, na.rm = TRUE),
    Skewness = skewness(x),
    Kurtosis = kurtosis(x))
}
print(round(data.frame(Age = desc_stats(titanic$Age),
                       Fare = desc_stats(titanic$Fare)), 3))

# Outliers using the IQR method
find_outliers_iqr <- function(x) {
  q1 <- quantile(x, 0.25, na.rm = TRUE)
  q3 <- quantile(x, 0.75, na.rm = TRUE)
  iqr <- q3 - q1
  lower <- q1 - 1.5 * iqr
  upper <- q3 + 1.5 * iqr
  list(lower = lower, upper = upper, outliers = x[x < lower | x > upper])
}
for (col in c("Age", "Fare")) {
  res <- find_outliers_iqr(titanic[[col]])
  cat(col, "-> lower:", round(res$lower, 2), " upper:", round(res$upper, 2),
      " outliers:", length(res$outliers), "\n")
}

# Option 1: capping (winsorizing)
cap_outliers <- function(x) {
  r <- find_outliers_iqr(x)
  x[x < r$lower] <- r$lower
  x[x > r$upper] <- r$upper
  x
}
titanic_capped <- titanic
titanic_capped$Age  <- cap_outliers(titanic$Age)
titanic_capped$Fare <- cap_outliers(titanic$Fare)

# Option 2: removal
remove_outliers <- function(df, col) {
  r <- find_outliers_iqr(df[[col]])
  df[df[[col]] >= r$lower & df[[col]] <= r$upper, ]
}
titanic_removed <- remove_outliers(remove_outliers(titanic, "Age"), "Fare")
cat("Rows after removing outliers:", nrow(titanic_removed), "\n")

# PLOT WINDOW 1: boxplots before and after outlier handling
new_win(10, 6)
par(mfrow = c(1, 2))
boxplot(titanic$Age, titanic$Fare, names = c("Age", "Fare"),
        main = "BEFORE outlier handling", col = c("skyblue", "salmon"))
boxplot(titanic_capped$Age, titanic_capped$Fare, names = c("Age", "Fare"),
        main = "AFTER outlier handling (capping)", col = c("skyblue", "salmon"))
par(mfrow = c(1, 1))
save_plot("Q1_boxplots_before_after")

print(round(data.frame(Age = desc_stats(titanic_capped$Age),
                       Fare = desc_stats(titanic_capped$Fare)), 3))


# =====================================================================
# Q2. Exploratory Data Analysis and Data Visualization (Iris)
# =====================================================================
data(iris)
str(iris)
summary(iris)
lv <- levels(iris$Species)

# PLOT WINDOW 2: histograms (top row), box plots and density plot (bottom row)
new_win(13, 8)
par(mfrow = c(2, 3))
hist(iris$Sepal.Length, col = "steelblue", border = "white",
     main = "Histogram: Sepal Length", xlab = "Sepal.Length")
hist(iris$Petal.Length, col = "orange", border = "white",
     main = "Histogram: Petal Length", xlab = "Petal.Length")
hist(iris$Petal.Width, col = "seagreen", border = "white",
     main = "Histogram: Petal Width", xlab = "Petal.Width")
boxplot(Petal.Length ~ Species, data = iris, col = cols3,
        main = "Box Plot: Petal Length by Species")
boxplot(Sepal.Width ~ Species, data = iris, col = cols3,
        main = "Box Plot: Sepal Width by Species")
d <- lapply(split(iris$Petal.Width, iris$Species), density)
plot(NA, xlim = range(sapply(d, function(z) z$x)),
     ylim = range(sapply(d, function(z) z$y)),
     xlab = "Petal.Width", ylab = "Density",
     main = "Density Plot: Petal Width by Species")
for (k in 1:3) lines(d[[k]], col = cols3[k], lwd = 2)
legend("topright", legend = lv, col = cols3, lwd = 2, cex = 0.8)
par(mfrow = c(1, 1))
save_plot("Q2_hist_box_density")

# PLOT WINDOW 3: scatter plot
new_win()
plot(iris$Sepal.Length, iris$Sepal.Width, col = cols3[iris$Species], pch = 19,
     xlab = "Sepal.Length", ylab = "Sepal.Width",
     main = "Scatter Plot: Sepal Length vs Sepal Width")
abline(lm(Sepal.Width ~ Sepal.Length, data = iris), lwd = 2)
legend("topright", legend = lv, col = cols3, pch = 19)
save_plot("Q2_scatter_plot")

# PLOT WINDOW 4: scatter plot matrix
new_win()
pairs(iris[, 1:4], col = cols3[iris$Species], pch = 19,
      main = "Scatter Plot Matrix")
save_plot("Q2_scatter_matrix")

# PLOT WINDOW 5: bubble chart (bubble size = Petal.Width)
new_win()
symbols(iris$Sepal.Length, iris$Petal.Length, circles = iris$Petal.Width,
        inches = 0.3, fg = "white", bg = adjustcolor(cols3[iris$Species], 0.5),
        xlab = "Sepal.Length", ylab = "Petal.Length",
        main = "Bubble Chart (bubble size = Petal Width)")
legend("topleft", legend = lv, col = cols3, pch = 19)
save_plot("Q2_bubble_chart")

# PLOT WINDOW 6: parallel coordinate plot
new_win()
parcoord(iris[, 1:4], col = cols3[iris$Species], var.label = TRUE,
         main = "Parallel Coordinate Plot of Iris")
legend("topright", legend = lv, col = cols3, lwd = 2)
save_plot("Q2_parallel_coordinates")

# PLOT WINDOW 7: Andrews curves
# f(t) = x1/sqrt(2) + x2*sin(t) + x3*cos(t) + x4*sin(2t)
new_win()
X <- scale(iris[, 1:4])
t_seq <- seq(-pi, pi, length.out = 200)
curves <- sapply(1:nrow(X), function(i) {
  X[i, 1] / sqrt(2) + X[i, 2] * sin(t_seq) + X[i, 3] * cos(t_seq) +
    X[i, 4] * sin(2 * t_seq)
})
matplot(t_seq, curves, type = "l", lty = 1, col = cols3[iris$Species],
        xlab = "t", ylab = "f(t)", main = "Andrews Curves of Iris Dataset")
legend("topright", legend = lv, col = cols3, lwd = 2)
save_plot("Q2_andrews_curves")

# Correlation matrix
cor_matrix <- cor(iris[, 1:4])
print(round(cor_matrix, 3))

# PLOT WINDOW 8: correlation heatmap
new_win(8, 7)
n <- ncol(cor_matrix)
image(1:n, 1:n, t(cor_matrix[n:1, ]),
      col = colorRampPalette(c("blue", "white", "red"))(100), zlim = c(-1, 1),
      axes = FALSE, xlab = "", ylab = "", main = "Correlation Heatmap")
axis(1, 1:n, colnames(cor_matrix), cex.axis = 0.8)
axis(2, 1:n, rev(rownames(cor_matrix)), las = 1, cex.axis = 0.8)
for (i in 1:n) for (j in 1:n) text(j, n - i + 1, round(cor_matrix[i, j], 2))
save_plot("Q2_correlation_heatmap")

# Interpretation:
# - Petal.Length & Petal.Width  : very strong positive (~0.96)
# - Sepal.Length & Petal.Length : strong positive (~0.87)
# - Sepal.Length & Petal.Width  : strong positive (~0.82)
# - Sepal.Width vs the others   : weak or negative (~ -0.12 to -0.43)


# =====================================================================
# Q3. Simple and Multiple Linear Regression (Housing Price)
# =====================================================================
url_housing <- "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"
housing <- read.csv(url_housing)
str(housing)
housing <- na.omit(housing)

# Price = median_house_value, Area = total_rooms, Bedrooms = total_bedrooms,
# Age = housing_median_age, plus population, households, median_income
set.seed(123)
idx   <- sample(seq_len(nrow(housing)), size = round(0.8 * nrow(housing)))
train <- housing[idx, ]
test  <- housing[-idx, ]

# Simple linear regression
slr <- lm(median_house_value ~ total_rooms, data = train)
summary(slr)

# Multiple linear regression
mlr <- lm(median_house_value ~ total_rooms + total_bedrooms + housing_median_age +
            population + households + median_income, data = train)
summary(mlr)

# Relationship between variables
print(round(cor(train[, c("median_house_value", "total_rooms", "total_bedrooms",
                          "housing_median_age", "population", "households",
                          "median_income")]), 3))
print(round(confint(mlr), 3))

# Evaluation: R-squared, Adj R-squared, MAE, RMSE
evaluate_model <- function(model, newdata, actual) {
  pred <- predict(model, newdata)
  s <- summary(model)
  data.frame(R_squared     = s$r.squared,
             Adj_R_squared = s$adj.r.squared,
             MAE  = mean(abs(actual - pred)),
             RMSE = sqrt(mean((actual - pred)^2)))
}
res_slr <- evaluate_model(slr, test, test$median_house_value)
res_mlr <- evaluate_model(mlr, test, test$median_house_value)
comparison_lr <- rbind(Simple_LR = res_slr, Multiple_LR = res_mlr)
print(round(comparison_lr, 4))

# PLOT WINDOW 9: residual diagnostics, simple regression
new_win(9, 8)
par(mfrow = c(2, 2)); plot(slr)
par(mfrow = c(1, 1))
save_plot("Q3_residuals_simple_LR")

# PLOT WINDOW 10: residual diagnostics, multiple regression
new_win(9, 8)
par(mfrow = c(2, 2)); plot(mlr)
par(mfrow = c(1, 1))
save_plot("Q3_residuals_multiple_LR")

# PLOT WINDOW 11: residual vs fitted, histogram and Q-Q plot (multiple LR)
new_win(13, 5)
par(mfrow = c(1, 3))
plot(fitted(mlr), resid(mlr), pch = 19, col = rgb(0, 0, 0, 0.2),
     xlab = "Fitted values", ylab = "Residuals", main = "Residuals vs Fitted")
abline(h = 0, col = "red", lwd = 2)
hist(resid(mlr), breaks = 50, col = "lightblue",
     main = "Histogram of Residuals", xlab = "Residuals")
qqnorm(resid(mlr)); qqline(resid(mlr), col = "red")
par(mfrow = c(1, 1))
save_plot("Q3_residual_analysis")

shapiro.test(sample(resid(mlr), 5000))

# Compare models
AIC(slr, mlr)
anova(slr, mlr)
# The model with higher R-squared / Adj. R-squared and lower MAE / RMSE
# (normally the Multiple LR) is the better predictor.


# =====================================================================
# Q4. Logistic Regression and Model Evaluation (UCLA Admission)
# =====================================================================
admit_urls <- c("https://stats.idre.ucla.edu/stat/data/binary.csv",
                "http://www.ats.ucla.edu/stat/data/binary.csv",
                "http://md.psych.bio.uni-goettingen.de/mv/data/div/example_ucla.csv")
admit <- NULL
for (u in admit_urls) {
  admit <- tryCatch(read.csv(u), error = function(e) NULL, warning = function(w) NULL)
  if (!is.null(admit) && all(c("admit", "gre", "gpa", "rank") %in% names(admit))) {
    cat("Loaded from:", u, "\n")
    break
  }
  admit <- NULL
}
if (is.null(admit)) stop("Download failed. Save binary.csv manually and use read.csv('binary.csv').")

str(admit)
summary(admit)
admit$rank <- factor(admit$rank)
table(admit$admit, admit$rank)

# Logistic regression model
logit_model <- glm(admit ~ gre + gpa + rank, data = admit, family = binomial(link = "logit"))
summary(logit_model)

# Coefficients and odds ratios
coef_table <- coef(summary(logit_model))
print(round(coef_table, 4))
odds_ratios <- exp(cbind(OR = coef(logit_model), confint(logit_model)))
print(round(odds_ratios, 4))

# Significance of predictors
p_values <- coef_table[, "Pr(>|z|)"]
print(data.frame(Predictor = names(p_values),
                 P_value = round(p_values, 4),
                 Significant = ifelse(p_values < 0.05, "Yes", "No")))

# Likelihood Ratio Test
null_model <- glm(admit ~ 1, data = admit, family = binomial)
lr_stat <- logit_model$null.deviance - logit_model$deviance
lr_df   <- logit_model$df.null - logit_model$df.residual
lr_p    <- pchisq(lr_stat, df = lr_df, lower.tail = FALSE)
cat("LR Test: Chi-square =", round(lr_stat, 4), ", df =", lr_df,
    ", p-value =", format.pval(lr_p, digits = 4), "\n")
anova(null_model, logit_model, test = "Chisq")

# Hosmer-Lemeshow Test (written by hand)
hosmer_lemeshow <- function(y, p, g = 10) {
  breaks <- unique(quantile(p, probs = seq(0, 1, length.out = g + 1)))
  grp  <- cut(p, breaks = breaks, include.lowest = TRUE)
  obs1 <- tapply(y, grp, sum)
  exp1 <- tapply(p, grp, sum)
  n_g  <- tapply(y, grp, length)
  obs0 <- n_g - obs1
  exp0 <- n_g - exp1
  stat <- sum((obs1 - exp1)^2 / exp1 + (obs0 - exp0)^2 / exp0)
  df   <- length(n_g) - 2
  list(statistic = stat, df = df, p.value = pchisq(stat, df, lower.tail = FALSE))
}
hl <- hosmer_lemeshow(admit$admit, fitted(logit_model), g = 10)
cat("Hosmer-Lemeshow: Chi-square =", round(hl$statistic, 4), ", df =", hl$df,
    ", p-value =", round(hl$p.value, 4), "\n")   # p > 0.05 -> model fits well

# Confusion matrix and metrics
admit$prob <- predict(logit_model, type = "response")
admit$pred <- ifelse(admit$prob >= 0.5, 1, 0)
conf_mat <- table(Predicted = factor(admit$pred, levels = c(0, 1)),
                  Actual    = factor(admit$admit, levels = c(0, 1)))
print(conf_mat)

TP <- conf_mat["1", "1"]; TN <- conf_mat["0", "0"]
FP <- conf_mat["1", "0"]; FN <- conf_mat["0", "1"]
accuracy  <- (TP + TN) / sum(conf_mat)
precision <- ifelse((TP + FP) == 0, NA, TP / (TP + FP))
recall    <- TP / (TP + FN)
cat("Accuracy :", round(accuracy, 4),
    "\nPrecision:", round(precision, 4),
    "\nRecall   :", round(recall, 4), "\n")

# ROC curve and AUC (written by hand)
y <- admit$admit; p <- admit$prob
thresholds <- sort(unique(c(0, p, 1)), decreasing = TRUE)
tpr <- sapply(thresholds, function(th) mean(p[y == 1] >= th))
fpr <- sapply(thresholds, function(th) mean(p[y == 0] >= th))
auc_value <- sum(diff(fpr) * (head(tpr, -1) + tail(tpr, -1)) / 2)

# PLOT WINDOW 12: ROC curve
new_win(7, 6)
plot(fpr, tpr, type = "l", col = "blue", lwd = 2,
     xlab = "False Positive Rate (1 - Specificity)",
     ylab = "True Positive Rate (Sensitivity)",
     main = "ROC Curve - Logistic Regression")
abline(0, 1, lty = 2, col = "grey")
legend("bottomright", legend = paste("AUC =", round(auc_value, 4)), bty = "n")
save_plot("Q4_ROC_curve")
cat("AUC:", round(auc_value, 4), "\n")

# Predict for a new applicant
new_student <- data.frame(gre = 700, gpa = 3.8, rank = factor(2, levels = 1:4))
cat("Probability of admission:",
    round(predict(logit_model, new_student, type = "response"), 4), "\n")


# =====================================================================
# Q5. Classification Using k-NN, Naive Bayes and Decision Tree (Iris)
# =====================================================================
data(iris)
sum(is.na(iris))

# Stratified 70/30 train-test split
set.seed(42)
train_idx <- unlist(lapply(split(seq_len(nrow(iris)), iris$Species),
                           function(i) sample(i, round(0.7 * length(i)))))
train_data <- iris[train_idx, ]
test_data  <- iris[-train_idx, ]
cat("Training rows:", nrow(train_data), " Testing rows:", nrow(test_data), "\n")

# Scaling for k-NN (training mean and sd used for both sets)
mu  <- colMeans(train_data[, 1:4])
sdv <- apply(train_data[, 1:4], 2, sd)
train_scaled <- scale(train_data[, 1:4], center = mu, scale = sdv)
test_scaled  <- scale(test_data[, 1:4],  center = mu, scale = sdv)

# Helper: accuracy, precision, recall, F1 (macro-averaged)
get_metrics <- function(pred, actual, model_name) {
  pred <- factor(pred, levels = levels(actual))
  cm <- table(Predicted = pred, Actual = actual)
  print(cm)
  tp   <- diag(cm)
  prec <- tp / rowSums(cm)
  rec  <- tp / colSums(cm)
  f1   <- 2 * prec * rec / (prec + rec)
  data.frame(Model     = model_name,
             Accuracy  = sum(tp) / sum(cm),
             Precision = mean(prec, na.rm = TRUE),
             Recall    = mean(rec,  na.rm = TRUE),
             F1_Score  = mean(f1,   na.rm = TRUE))
}

# 1. k-NN
set.seed(42)
knn_pred <- knn(train = train_scaled, test = test_scaled,
                cl = train_data$Species, k = 5)
knn_res <- get_metrics(knn_pred, test_data$Species, "k-NN (k=5)")

k_values <- 1:20
k_acc <- sapply(k_values, function(k) {
  p <- knn(train_scaled, test_scaled, train_data$Species, k = k)
  mean(p == test_data$Species)
})

# PLOT WINDOW 13: k-NN accuracy vs k
new_win(8, 6)
plot(k_values, k_acc, type = "b", pch = 19, col = "blue",
     xlab = "k", ylab = "Accuracy", main = "k-NN: Accuracy vs k")
save_plot("Q5_knn_accuracy_vs_k")

# 2. Naive Bayes (Gaussian, written by hand)
nb_fit <- function(X, y) {
  classes <- levels(y)
  list(classes = classes,
       prior = sapply(classes, function(c) mean(y == c)),
       mu    = t(sapply(classes, function(c) colMeans(X[y == c, , drop = FALSE]))),
       sd    = t(sapply(classes, function(c) apply(X[y == c, , drop = FALSE], 2, sd))))
}
nb_predict <- function(model, X) {
  X <- as.matrix(X)
  scores <- sapply(seq_along(model$classes), function(k) {
    log(model$prior[k]) +
      rowSums(sapply(1:ncol(X), function(j)
        dnorm(X[, j], model$mu[k, j], model$sd[k, j], log = TRUE)))
  })
  factor(model$classes[max.col(scores)], levels = model$classes)
}
nb_model <- nb_fit(train_data[, 1:4], train_data$Species)
nb_pred  <- nb_predict(nb_model, test_data[, 1:4])
nb_res   <- get_metrics(nb_pred, test_data$Species, "Naive Bayes")

# 3. Decision Tree
dt_model <- rpart(Species ~ ., data = train_data, method = "class")
print(dt_model)

# PLOT WINDOW 14: decision tree
new_win(8, 6)
plot(dt_model, uniform = TRUE, margin = 0.1, main = "Decision Tree - Iris")
text(dt_model, use.n = TRUE, cex = 0.8)
save_plot("Q5_decision_tree")

dt_pred <- predict(dt_model, test_data[, 1:4], type = "class")
dt_res  <- get_metrics(dt_pred, test_data$Species, "Decision Tree")

# Compare models
comparison <- rbind(knn_res, nb_res, dt_res)
rownames(comparison) <- NULL
print(comparison, digits = 4)

best <- comparison[which.max(comparison$F1_Score), "Model"]
cat("Most suitable model (highest F1-score):", as.character(best), "\n")

# PLOT WINDOW 15: model comparison
new_win(9, 6)
barplot(t(as.matrix(comparison[, 2:5])), beside = TRUE,
        names.arg = comparison$Model, ylim = c(0, 1.15),
        col = c("steelblue", "orange", "darkgreen", "firebrick"),
        legend.text = TRUE, args.legend = list(x = "topright", cex = 0.8),
        main = "Classification Performance Comparison", ylab = "Score")
save_plot("Q5_model_comparison")

cat("\nDONE. 15 plot windows are open (stacked on top of each other).\n")
cat("All plots are also saved as PNG files in:", plot_dir, "\n")
# ===================== END OF SCRIPT =====================
