package common

// DiffStat 描述一次文件变更的行级增删。
type DiffStat struct {
	Path    string `json:"path"`
	Added   int    `json:"added"`
	Removed int    `json:"removed"`
	Status  string `json:"status"` // added | modified | deleted
}

// LineDiffStat 计算旧文本→新文本的行增删数（小文件用 LCS，大文件退化为前后缀裁剪）。
func LineDiffStat(path, oldText, newText string) DiffStat {
	a := LinesOf(oldText)
	b := LinesOf(newText)
	status := "modified"
	if oldText == "" && newText != "" {
		status = "added"
	} else if newText == "" && oldText != "" {
		status = "deleted"
	}

	// 先裁掉相同前后缀，缩小 LCS 规模
	start := 0
	for start < len(a) && start < len(b) && a[start] == b[start] {
		start++
	}
	endA, endB := len(a), len(b)
	for endA > start && endB > start && a[endA-1] == b[endB-1] {
		endA--
		endB--
	}
	midA, midB := a[start:endA], b[start:endB]
	n, m := len(midA), len(midB)
	if n*m > 4_000_000 {
		return DiffStat{Path: path, Added: m, Removed: n, Status: status}
	}
	dp := make([][]int, n+1)
	for i := range dp {
		dp[i] = make([]int, m+1)
	}
	for i := n - 1; i >= 0; i-- {
		for j := m - 1; j >= 0; j-- {
			if midA[i] == midB[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}
	added, removed := 0, 0
	for i, j := 0, 0; i < n || j < m; {
		if i < n && j < m && midA[i] == midB[j] {
			i++
			j++
		} else if i < n && (j == m || dp[i+1][j] >= dp[i][j+1]) {
			removed++
			i++
		} else {
			added++
			j++
		}
	}
	return DiffStat{Path: path, Added: added, Removed: removed, Status: status}
}

func DiffStatOf(path, oldText, newText string) DiffStat {
	return LineDiffStat(path, oldText, newText)
}
