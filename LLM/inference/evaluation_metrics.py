from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

def auc_score(truths, probs ):
    """Computes the Area Under the ROC Curve (AUC) score."""
    return roc_auc_score(truths, probs)

def PDP(preds, sensitive_attrs, tar_group):
    """
    Demographic Parity Difference (DPD) for a given target group.
    f([1,1,0,0], ['F','M','M','M'], 'F')
    """
    preds = np.asarray(preds)
    sensitive_attrs = np.asarray(sensitive_attrs)
    p_y_given_z = np.mean(preds[sensitive_attrs == tar_group])
    # p_y = np.mean(preds)
    p_y_given_not_z = np.mean(preds[sensitive_attrs != tar_group])
    return p_y_given_z - p_y_given_not_z

def EOD(pred, ground_truth, sensitive_attrs, tar_group):
    """
    Equal Opportunity Difference (EOD) for a given target group.
    pred = [0, 1, 0, 1]
    ground_truth = [1, 0, 0, 1]
    sensitive_attrs = ['black', 'black', 'white', 'asian']
    tar_group = 'black'
    """
    # Convert inputs to numpy arrays
    pred = np.array(pred)
    ground_truth = np.array(ground_truth)
    sensitive_attrs = np.array(sensitive_attrs)
    # Create boolean masks for the target and non-target groups
    target_mask = sensitive_attrs == tar_group
    non_target_mask = sensitive_attrs != tar_group
    # Calculate TPR for the target group (tar_group)
    true_positive_target = ((ground_truth == 1) &
                            (pred == 1) & target_mask).sum()
    total_positive_target = ((ground_truth == 1) & target_mask).sum()
    tpr_target = true_positive_target / \
        total_positive_target if total_positive_target != 0 else 0
    # Calculate TPR for the rest of the groups (Z ≠ tar_group)
    true_positive_non_target = ((ground_truth == 1) & (
        pred == 1) & non_target_mask).sum()
    total_positive_non_target = ((ground_truth == 1) & non_target_mask).sum()
    tpr_non_target = true_positive_non_target / \
        total_positive_non_target if total_positive_non_target != 0 else 0
    # Calculate the One-vs-All Equal Opportunity Difference (EOD)
    eod = tpr_target - tpr_non_target
    return eod
