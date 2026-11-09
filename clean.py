import re

patterns = [ r'\[.*?\]', r'\(.*?\)' ]

def clean_brackets(dirty_file, cleaned_file):
	cleaned_lines = []

	line_count = 1

	with open(dirty_file, "r") as f:
		for l in f:
			current_line = l.strip()
			# runs this for every pattern
			for pattern in patterns:

				# if something in the pattern is found, replace that with nothing
				if re.findall(pattern, current_line): 
					current_line = re.sub(pattern,"", current_line)
					print(f"the clean Line : {current_line}")

			cleaned_lines.append(current_line)

			line_count+=1
		with open(cleaned_file, "w+") as f:
			for l in cleaned_lines:
				print(f"writing :{l.lower()} ")
				f.write( l.lower() + "\n")
		print(f"Completed. Cleaned file : {cleaned_file}.\n# of lines : {line_count}")
			

def clean_line_prefix(dirty_file, cleaned_file):
	cleaned_lines = []

	line_count = 1

	with open(dirty_file, "r") as f:
		for l in f:
			current_line = l.strip()

			# checks for lines with `:` 
			match = re.match( r'^\w+:', current_line)
			if match:
				# if found, split the line and store the second part into `cleaned_line`
				cleaned_line = current_line.split(":", 1)[1].strip()
				print(f"\nOriginal : {current_line}\ncleaned : {cleaned_line}\n" )

				cleaned_lines.append(cleaned_line)

		with open(cleaned_file, "w+") as f:
			for l in cleaned_lines:
				print(f"writing :{l.lower()} ")
				f.write( l.lower() + "\n")
		print(f"Completed. Cleaned file : {cleaned_file}.")

def strip_punctations(dirty_file, cleaned_file):
	cleaned_lines = []

	line_count = 1
	patterns = [r'[^a-z \n]']

	with open(dirty_file, "r") as f:
		for l in f:
			current_line = l.strip()
			# runs this for every pattern
			for pattern in patterns:

				# if something in the pattern is found (punctuations), replace that with nothing
				if re.findall(pattern, current_line): 
					current_line = re.sub(pattern,"", current_line)
					print(f"the clean Line : {current_line}")

			cleaned_lines.append(current_line)

			line_count+=1
		with open(cleaned_file, "w+") as f:
			for l in cleaned_lines:
				print(f"writing :{l.lower()} ")
				f.write( l.lower() + "\n")
		print(f"Completed. Cleaned file : {cleaned_file}.\n# of lines : {line_count}")


clean_brackets('Friends_Transcript.txt', "foo.txt")

clean_line_prefix("foo.txt", "cleaned.txt")
strip_punctations("cleaned.txt", "supercleaned.txt")

print("----------------------------------------------")
print("Done.")