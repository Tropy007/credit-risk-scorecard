# Credit risk scorecard in R
# Rebuilds the main steps of the Python scorecard with dplyr, glm and ggplot2:
# clean the data, build features, bin them with weight of evidence (WoE), fit a
# logistic regression, scale it to points, and check it on a hold-out sample.
#
# Run from the project folder:  Rscript R/credit_risk_scorecard.R

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

# ---- 1. Load and check the data ----
raw <- read.csv("data/credit_card_default.csv")
stopifnot(!anyDuplicated(raw$ID), !anyNA(raw), all(raw$DEFAULT %in% c(0, 1)), all(raw$LIMIT_BAL > 0))
cat(sprintf("%d accounts, default rate %.1f%%\n", nrow(raw), 100 * mean(raw$DEFAULT)))

pay  <- as.matrix(select(raw, PAY_1:PAY_6))
bill <- pmax(as.matrix(select(raw, BILL_AMT1:BILL_AMT6)), 0)   # credit balances count as zero
paid <- as.matrix(select(raw, PAY_AMT1:PAY_AMT6))
clamp <- function(x, lo, hi) pmin(pmax(x, lo), hi)

# ---- 2. Build features ----
# Sex, marital status and age are left out: protected characteristics in lending.
accounts <- raw %>%
  transmute(
    default              = DEFAULT,
    pay_status_latest    = clamp(PAY_1, -2, 2),
    max_delinquency_6m   = pmax(apply(pay, 1, max), 0),
    months_delinquent_6m = rowSums(pay > 0),
    utilization          = clamp(bill[, 1] / LIMIT_BAL, 0, 1.5),
    avg_utilization_6m   = clamp(rowMeans(bill) / LIMIT_BAL, 0, 1.5),
    payment_ratio_6m     = clamp(ifelse(rowSums(bill) == 0, 1, rowSums(paid) / rowSums(bill)), 0, 2),
    balance_trend_6m     = clamp((bill[, 1] - bill[, 6]) / LIMIT_BAL, -1, 1),
    credit_limit         = LIMIT_BAL
  )
features <- setdiff(names(accounts), "default")

# ---- 3. Development and hold-out samples ----
# Uses the same 70/30 split as the Python notebook, so the two versions can be compared.
train_rows <- match(read.csv("data/train_ids.csv")$ID, raw$ID)
train <- accounts[train_rows, ]
test  <- accounts[-train_rows, ]

# ---- 4. Weight-of-evidence binning ----
# WoE = ln(share of good accounts / share of defaults). Positive means safer than average.
woe_table <- function(bin, y) {
  tibble(bin = bin, y = y) %>%
    group_by(bin) %>%
    summarise(accounts = n(), defaults = sum(y), .groups = "drop") %>%
    mutate(default_rate = defaults / accounts,
           good_share = (accounts - defaults + 0.5) / (sum(accounts - defaults) + 0.5),
           bad_share  = (defaults + 0.5) / (sum(defaults) + 0.5),
           woe = log(good_share / bad_share),
           iv  = (good_share - bad_share) * woe)
}

counts <- c("pay_status_latest", "max_delinquency_6m", "months_delinquent_6m")

# Count features: one bin per value, small top values merged (at least 5% of accounts).
# Other features: up to 6 quantile bins, reduced until the default rate moves in one direction.
find_breaks <- function(x, y, is_count) {
  if (is_count) {
    v <- sort(unique(x))
    while (length(v) > 2 && mean(x >= tail(v, 1)) < 0.05) v <- head(v, -1)
    return(c(-Inf, head(v, -1), Inf))
  }
  for (n in 6:2) {
    q <- unique(quantile(x, seq(0, 1, length.out = n + 1)))
    breaks <- c(-Inf, q[-c(1, length(q))], Inf)
    t <- woe_table(cut(x, breaks), y)
    step <- diff(t$default_rate)
    if ((all(step >= 0) || all(step <= 0)) && min(t$accounts) / length(x) >= 0.05) break
  }
  unname(breaks)
}

breaks <- lapply(setNames(features, features),
                 function(f) find_breaks(train[[f]], train$default, f %in% counts))
tables <- lapply(setNames(features, features),
                 function(f) woe_table(cut(train[[f]], breaks[[f]]), train$default))
iv <- sort(sapply(tables, function(t) sum(t$iv)), decreasing = TRUE)
cat("\nInformation value\n"); print(round(iv, 3))

to_woe <- function(data, cols) {
  as.data.frame(lapply(setNames(cols, cols), function(f) {
    t <- tables[[f]]
    t$woe[match(cut(data[[f]], breaks[[f]]), t$bin)]
  }))
}

# ---- 5. Logistic regression ----
# Every coefficient should be negative (safer WoE, lower risk). If one turns positive it
# overlaps with another feature, so the largest is dropped and the model is refitted.
used <- names(iv)[iv >= 0.02]
repeat {
  model <- glm(default ~ ., data = cbind(default = train$default, to_woe(train, used)), family = binomial)
  b <- coef(model)[-1]
  if (all(b <= 0)) break
  cat("Dropped (wrong sign):", names(which.max(b)), "\n")
  used <- setdiff(used, names(which.max(b)))
}
cat("\nModel\n"); print(round(summary(model)$coefficients, 4))

# ---- 6. Scale to points: 600 points = 50:1 odds, every 20 points doubles the odds ----
per_point <- 20 / log(2)
offset <- 600 - per_point * log(50)
points <- bind_rows(lapply(used, function(f) {
  tables[[f]] %>%
    transmute(feature = f, bin = as.character(bin), accounts, default_rate, woe,
              points = round(-per_point * coef(model)[[f]] * woe +
                               (offset - per_point * coef(model)[[1]]) / length(used)))
}))
score <- function(data) {
  Reduce(`+`, lapply(used, function(f) {
    t <- filter(points, feature == f)
    t$points[match(as.character(cut(data[[f]], breaks[[f]])), t$bin)]
  }))
}
train$score <- score(train)
test$score  <- score(test)
stopifnot(!anyNA(train$score), !anyNA(test$score))

# ---- 7. Check on the hold-out sample ----
gini <- function(y, s) {                       # from the rank-sum (Mann-Whitney) statistic
  r <- rank(-s); n1 <- sum(y); n0 <- sum(1 - y)
  2 * (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) - 1
}
ks <- function(y, s) unname(suppressWarnings(ks.test(s[y == 1], s[y == 0])$statistic))

results <- tibble(
  measure = c("Gini", "KS", "Approval rate at 520+ (%)", "Default rate, all accounts (%)",
              "Default rate, approved (%)"),
  value = round(c(gini(test$default, test$score), ks(test$default, test$score),
                  100 * mean(test$score >= 520), 100 * mean(test$default),
                  100 * mean(test$default[test$score >= 520])), 3))
cat("\nHold-out results (", nrow(test), " accounts)\n", sep = ""); print(as.data.frame(results))

cuts <- quantile(train$score, c(0.2, 0.4, 0.6, 0.8))
grades <- test %>%
  mutate(grade = cut(score, c(-Inf, cuts, Inf), labels = c("E", "D", "C", "B", "A"))) %>%
  group_by(grade) %>%
  summarise(accounts = n(), default_rate = mean(default), .groups = "drop") %>%
  mutate(grade = factor(grade, levels = c("A", "B", "C", "D", "E")))
cat("\nRisk grades\n"); print(as.data.frame(arrange(grades, grade)))

write.csv(points, "R/points_table.csv", row.names = FALSE)
write.csv(results, "R/holdout_results.csv", row.names = FALSE)

# ---- 8. Charts ----
theme_set(theme_minimal(base_size = 13))
p1 <- ggplot(grades, aes(grade, 100 * default_rate)) +
  geom_col(fill = "#0f766e", width = 0.7) +
  geom_text(aes(label = sprintf("%.1f%%", 100 * default_rate)), vjust = -0.5) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Default rate by risk grade", subtitle = "Hold-out sample, A = lowest risk",
       x = "Risk grade", y = "Default rate (%)")
ggsave("images/r/default_rate_by_grade.png", p1, width = 7, height = 4.5, dpi = 150, bg = "white")

p2 <- test %>%
  mutate(outcome = ifelse(default == 1, "Defaulted", "Did not default")) %>%
  ggplot(aes(score, fill = outcome)) +
  geom_histogram(aes(y = after_stat(density)), binwidth = 5, position = "identity", alpha = 0.6) +
  geom_vline(xintercept = 520, linetype = "dashed") +
  scale_fill_manual(values = c("Defaulted" = "#c2410c", "Did not default" = "#0f766e")) +
  labs(title = "Scores separate the two groups", subtitle = "Hold-out sample, dashed line = 520 cutoff",
       x = "Score", y = "Density", fill = NULL) +
  theme(legend.position = "top")
ggsave("images/r/score_distribution.png", p2, width = 7, height = 4.5, dpi = 150, bg = "white")
